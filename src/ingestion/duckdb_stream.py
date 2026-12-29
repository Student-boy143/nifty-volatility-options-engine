"""
Buffered DuckDB Stream Writer for Real-Time Market Ticks.
Batches NormalizedTick records by queue size or elapsed flush interval, appending
to DuckDB when available or falling back cleanly to an in-memory/dry-run buffer.
"""

from __future__ import annotations

import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Union

import pandas as pd

from src.config import DB_PATH
from src.ingestion.ws_client import NormalizedTick

try:
    import duckdb  # type: ignore
except ImportError:  # pragma: no cover - covered via fallback/dry-run tests
    duckdb = None  # type: ignore

_VALID_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TICK_COLUMNS = (
    "symbol",
    "timestamp",
    "ltp",
    "open_interest",
    "volume",
    "bid",
    "ask",
)


class DuckDBTickStreamBuffer:
    """
    Buffered batch writer for streaming NormalizedTick events into DuckDB.

    Flushes automatically when the internal queue reaches `batch_size` or when
    elapsed time since the last flush meets `flush_interval_seconds`. Falls back
    to an in-memory buffer when `dry_run=True`, when `duckdb` is unavailable, or
    when `fallback_to_memory=True` and DuckDB raises a connection/lock error.
    """

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        table_name: str = "live_market_ticks",
        batch_size: int = 100,
        flush_interval_seconds: float = 5.0,
        dry_run: bool = False,
        fallback_to_memory: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if flush_interval_seconds < 0.0:
            raise ValueError("flush_interval_seconds must be >= 0.0.")
        if not _VALID_TABLE_NAME.match(table_name):
            raise ValueError(f"Invalid DuckDB table name: '{table_name}'")

        self.db_path = str(DB_PATH if db_path is None else db_path)
        self.table_name = table_name
        self.batch_size = int(batch_size)
        self.flush_interval_seconds = float(flush_interval_seconds)
        self.dry_run = bool(dry_run)
        self.fallback_to_memory = bool(fallback_to_memory)
        self._clock = clock

        self._queue: Deque[NormalizedTick] = deque()
        self._memory_buffer: List[Dict[str, Any]] = []
        self._flushed_count: int = 0
        self._flush_calls: int = 0
        self._last_flush_at: float = self._clock()
        self._persistent_conn: Any = None
        self.using_memory_fallback: bool = self.dry_run or (duckdb is None)
        self.last_error: Optional[str] = None

    @property
    def pending_count(self) -> int:
        """Number of ticks currently queued waiting to be flushed."""
        return len(self._queue)

    @property
    def flushed_count(self) -> int:
        """Total number of ticks flushed so far."""
        return self._flushed_count

    @property
    def flush_calls(self) -> int:
        """Total number of non-empty batch flushes executed."""
        return self._flush_calls

    @property
    def memory_buffer(self) -> List[Dict[str, Any]]:
        """Copy of ticks stored in the in-memory/dry-run buffer."""
        return list(self._memory_buffer)

    def should_flush(self) -> bool:
        """Return True if queued ticks meet batch_size or elapsed flush_interval_seconds."""
        if not self._queue:
            return False
        if len(self._queue) >= self.batch_size:
            return True
        if self.flush_interval_seconds > 0.0:
            elapsed = self._clock() - self._last_flush_at
            if elapsed >= self.flush_interval_seconds:
                return True
        return False

    def add_tick(self, tick: NormalizedTick) -> int:
        """
        Enqueue a NormalizedTick and flush immediately if batch/time thresholds are met.
        Returns the number of ticks flushed (0 if still buffered).
        """
        if not isinstance(tick, NormalizedTick):
            raise TypeError("tick must be a NormalizedTick instance.")
        self._queue.append(tick)
        if self.should_flush():
            return self.flush(force=True)
        return 0

    def add_ticks(self, ticks: Iterable[NormalizedTick]) -> int:
        """
        Enqueue multiple NormalizedTick records and return total flushed count triggered.
        """
        total_flushed = 0
        for tick in ticks:
            total_flushed += self.add_tick(tick)
        return total_flushed

    def _ensure_table(self, conn: Any) -> None:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self.table_name} (
                symbol VARCHAR,
                timestamp TIMESTAMP,
                ltp DOUBLE,
                open_interest BIGINT,
                volume BIGINT,
                bid DOUBLE,
                ask DOUBLE
            )
            """
        )

    def _write_batch_duckdb(self, rows: List[Dict[str, Any]]) -> None:
        if duckdb is None:
            raise RuntimeError("duckdb package is not installed.")

        batch_df = pd.DataFrame(rows, columns=list(_TICK_COLUMNS))
        if self.db_path == ":memory:":
            if self._persistent_conn is None:
                self._persistent_conn = duckdb.connect(":memory:")
            conn = self._persistent_conn
            close_after = False
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = duckdb.connect(self.db_path, read_only=False)
            close_after = True

        try:
            self._ensure_table(conn)
            conn.register("_ws_tick_batch", batch_df)
            try:
                conn.execute(f"INSERT INTO {self.table_name} SELECT * FROM _ws_tick_batch")
            finally:
                conn.unregister("_ws_tick_batch")
        finally:
            if close_after:
                conn.close()

    def flush(self, force: bool = True) -> int:
        """
        Flush queued ticks to DuckDB or in-memory fallback buffer.
        Returns the number of ticks flushed in this call.
        """
        if not self._queue:
            self._last_flush_at = self._clock()
            return 0

        if not force and not self.should_flush():
            return 0

        batch: List[Dict[str, Any]] = [self._queue.popleft().to_dict() for _ in range(len(self._queue))]
        count = len(batch)

        if self.dry_run or duckdb is None:
            self.using_memory_fallback = True
            self._memory_buffer.extend(batch)
        else:
            try:
                self._write_batch_duckdb(batch)
                self.using_memory_fallback = False
                self.last_error = None
            except Exception as exc:
                self.last_error = str(exc)
                if not self.fallback_to_memory:
                    # Restore batch order on failure if fallback is disabled
                    for item in reversed(batch):
                        self._queue.appendleft(NormalizedTick(**item))
                    raise
                self.using_memory_fallback = True
                self._memory_buffer.extend(batch)

        self._flushed_count += count
        self._flush_calls += 1
        self._last_flush_at = self._clock()
        return count

    def read_flushed(self) -> pd.DataFrame:
        """
        Return flushed ticks as a DataFrame from memory buffer or DuckDB table.
        """
        if self.using_memory_fallback or self.dry_run or duckdb is None:
            if not self._memory_buffer:
                return pd.DataFrame(columns=list(_TICK_COLUMNS))
            return pd.DataFrame(self._memory_buffer, columns=list(_TICK_COLUMNS))

        if self.db_path == ":memory:":
            if self._persistent_conn is None:
                return pd.DataFrame(columns=list(_TICK_COLUMNS))
            self._ensure_table(self._persistent_conn)
            return self._persistent_conn.execute(f"SELECT * FROM {self.table_name}").fetchdf()

        if not Path(self.db_path).exists():
            return pd.DataFrame(columns=list(_TICK_COLUMNS))

        conn = duckdb.connect(self.db_path, read_only=True)
        try:
            tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
            if self.table_name not in tables:
                return pd.DataFrame(columns=list(_TICK_COLUMNS))
            return conn.execute(f"SELECT * FROM {self.table_name}").fetchdf()
        finally:
            conn.close()

    def close(self) -> int:
        """Flush remaining ticks and close any persistent DuckDB connection."""
        flushed = self.flush(force=True)
        if self._persistent_conn is not None:
            self._persistent_conn.close()
            self._persistent_conn = None
        return flushed

    def __enter__(self) -> "DuckDBTickStreamBuffer":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

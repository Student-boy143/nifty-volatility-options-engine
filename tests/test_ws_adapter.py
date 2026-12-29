"""
Offline unit tests for WebSocket live feed adapter and DuckDB tick stream buffer.
"""

from __future__ import annotations

import asyncio
import datetime
import math
from pathlib import Path
from typing import List

import pytest

import src.ingestion.duckdb_stream as duckdb_stream
from src.ingestion.duckdb_stream import DuckDBTickStreamBuffer
from src.ingestion.ws_client import (
    BaseFeedAdapter,
    MockReplayAdapter,
    NormalizedTick,
    normalize_tick,
)


def test_normalize_tick_generic_and_provider_shapes():
    # Generic shape with ISO timestamp
    generic = normalize_tick(
        {
            "symbol": "NIFTY",
            "timestamp": "2026-01-15T09:15:30Z",
            "ltp": 24610.5,
            "open_interest": 125000,
            "volume": 8400,
            "bid": 24610.0,
            "ask": 24611.0,
        },
        provider="generic",
    )
    assert isinstance(generic, NormalizedTick)
    assert generic.symbol == "NIFTY"
    assert generic.timestamp == datetime.datetime(2026, 1, 15, 9, 15, 30)
    assert generic.ltp == 24610.5
    assert generic.open_interest == 125000
    assert generic.volume == 8400
    assert generic.bid == 24610.0
    assert generic.ask == 24611.0

    # Kite shape with nested depth and epoch seconds
    kite = normalize_tick(
        {
            "tradingsymbol": "NIFTY26JAN24500CE",
            "exchange_timestamp": 1768468530,
            "last_price": 142.25,
            "oi": 540000,
            "volume_traded": 91200,
            "depth": {
                "buy": [{"price": 142.0, "quantity": 75}],
                "sell": [{"price": 142.5, "quantity": 75}],
            },
        },
        provider="kite",
    )
    assert kite.symbol == "NIFTY26JAN24500CE"
    assert kite.ltp == 142.25
    assert kite.open_interest == 540000
    assert kite.volume == 91200
    assert kite.bid == 142.0
    assert kite.ask == 142.5

    # Upstox nested ff.marketFF shape with epoch milliseconds string
    upstox = normalize_tick(
        {
            "instrument_key": "NSE_FO|48210",
            "ff": {
                "marketFF": {
                    "ltpc": {"ltp": 88.4, "ltt": "1768468530000"},
                    "eFeedDetails": {"oi": 310000, "vtt": 45000},
                    "marketLevel": {"bidAskQuote": [{"bidP": 88.1, "askP": 88.6}]},
                }
            },
        },
        provider="upstox",
    )
    assert upstox.symbol == "NSE_FO|48210"
    assert upstox.timestamp == datetime.datetime.fromtimestamp(1768468530, tz=datetime.timezone.utc).replace(tzinfo=None)
    assert upstox.ltp == 88.4
    assert upstox.open_interest == 310000
    assert upstox.volume == 45000
    assert upstox.bid == 88.1
    assert upstox.ask == 88.6

    # Dhan shape
    dhan = normalize_tick(
        {
            "security_id": "1333",
            "LTP": 52120.75,
            "LTT": "2026-01-15T09:16:00",
            "OI": 210000,
            "total_traded_volume": 12000,
            "best_bid_price": 52119.0,
            "best_ask_price": 52122.0,
        },
        provider="dhan",
    )
    assert dhan.symbol == "1333"
    assert dhan.ltp == 52120.75
    assert dhan.open_interest == 210000
    assert dhan.volume == 12000
    assert dhan.bid == 52119.0
    assert dhan.ask == 52122.0


def test_normalize_tick_malformed_and_missing_fields():
    # Empty dict safely defaults
    empty = normalize_tick({})
    assert empty.symbol == "UNKNOWN"
    assert isinstance(empty.timestamp, datetime.datetime)
    assert empty.ltp == 0.0
    assert empty.open_interest == 0
    assert empty.volume == 0
    assert empty.bid == 0.0
    assert empty.ask == 0.0

    # NaN, inf, None, negative, and non-numeric values sanitize cleanly
    dirty = normalize_tick(
        {
            "symbol": "  BANKNIFTY  ",
            "timestamp": "not-a-timestamp",
            "ltp": float("nan"),
            "open_interest": None,
            "volume": "invalid",
            "bid": float("inf"),
            "ask": -12.5,
        }
    )
    assert dirty.symbol == "BANKNIFTY"
    assert math.isfinite(dirty.ltp) and dirty.ltp == 0.0
    assert dirty.open_interest == 0
    assert dirty.volume == 0
    assert dirty.bid == 0.0
    assert dirty.ask == 0.0

    with pytest.raises(ValueError, match="mapping"):
        normalize_tick(None)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported provider"):
        normalize_tick({"symbol": "NIFTY"}, provider="unknown_broker")


def test_mock_replay_adapter_deterministic_streaming():
    async def collect() -> List[NormalizedTick]:
        adapter = MockReplayAdapter(symbols=("NIFTY", "BANKNIFTY"), num_ticks=4)
        await adapter.connect()
        assert adapter.connected is True
        ticks = [t async for t in adapter.stream_ticks()]
        await adapter.disconnect()
        assert adapter.connected is False
        return ticks

    run1 = asyncio.run(collect())
    run2 = asyncio.run(collect())

    assert len(run1) == 4
    assert run1 == run2
    assert [t.symbol for t in run1] == ["NIFTY", "BANKNIFTY", "NIFTY", "BANKNIFTY"]
    assert run1[0].bid < run1[0].ltp < run1[0].ask


def test_backoff_state_tracking_and_reconnect():
    sleep_delays: List[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    async def run_recovery() -> List[NormalizedTick]:
        adapter = MockReplayAdapter(
            symbols=("NIFTY",),
            num_ticks=2,
            fail_attempts=2,
            initial_backoff=1.0,
            backoff_factor=2.0,
            max_backoff=10.0,
            max_retries=3,
        )
        assert isinstance(adapter, BaseFeedAdapter)
        ticks = [t async for t in adapter.stream_with_reconnect(sleep_fn=fake_sleep)]
        # Reset backoff after healthy connect
        assert adapter.retry_count == 0
        assert adapter.current_backoff == 0.0
        assert adapter.connected is False
        return ticks

    ticks = asyncio.run(run_recovery())
    assert len(ticks) == 2
    assert sleep_delays == [1.0, 2.0]

    # Exhausting max_retries raises ConnectionError and tracks final backoff state
    exhaust_delays: List[float] = []

    async def fake_sleep_exhaust(delay: float) -> None:
        exhaust_delays.append(delay)

    async def run_exhaust() -> None:
        adapter = MockReplayAdapter(
            fail_attempts=5,
            initial_backoff=0.5,
            backoff_factor=2.0,
            max_backoff=1.5,
            max_retries=2,
        )
        async for _ in adapter.stream_with_reconnect(sleep_fn=fake_sleep_exhaust):
            pass

    with pytest.raises(ConnectionError, match="Simulated connection failure #3"):
        asyncio.run(run_exhaust())
    assert exhaust_delays == [0.5, 1.0]


def test_duckdb_stream_buffer_batch_and_time_flush_dry_run():
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    buf = DuckDBTickStreamBuffer(
        batch_size=3,
        flush_interval_seconds=5.0,
        dry_run=True,
        clock=fake_clock,
    )
    t0 = normalize_tick({"symbol": "NIFTY", "ltp": 24500.0, "timestamp": "2026-01-15T09:15:00"})
    t1 = normalize_tick({"symbol": "NIFTY", "ltp": 24501.0, "timestamp": "2026-01-15T09:15:01"})
    t2 = normalize_tick({"symbol": "NIFTY", "ltp": 24502.0, "timestamp": "2026-01-15T09:15:02"})
    t3 = normalize_tick({"symbol": "NIFTY", "ltp": 24503.0, "timestamp": "2026-01-15T09:15:03"})

    # Below batch_size (3) and interval (< 5s): stays buffered
    assert buf.add_tick(t0) == 0
    assert buf.add_tick(t1) == 0
    assert buf.pending_count == 2
    assert buf.flushed_count == 0

    # 3rd tick hits batch_size -> flushes 3
    assert buf.add_tick(t2) == 3
    assert buf.pending_count == 0
    assert buf.flushed_count == 3
    assert buf.flush_calls == 1

    # Advance clock past flush_interval_seconds -> 4th tick flushes on time threshold
    now[0] += 6.0
    assert buf.add_tick(t3) == 1
    assert buf.flushed_count == 4
    assert buf.flush_calls == 2
    assert len(buf.memory_buffer) == 4
    assert buf.read_flushed()["ltp"].tolist() == [24500.0, 24501.0, 24502.0, 24503.0]


def test_duckdb_stream_buffer_duckdb_and_lock_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. End-to-end MockReplayAdapter -> DuckDBTickStreamBuffer (uses duckdb if installed, else memory fallback)
    async def produce_and_buffer() -> DuckDBTickStreamBuffer:
        adapter = MockReplayAdapter(
            provider="kite",
            payloads=[
                {"tradingsymbol": "NIFTY", "last_price": 24500.0, "oi": 1000, "volume_traded": 50},
                {"tradingsymbol": "NIFTY", "last_price": 24505.0, "oi": 1100, "volume_traded": 75},
                {"tradingsymbol": "NIFTY", "last_price": 24510.0, "oi": 1200, "volume_traded": 90},
            ],
        )
        buffer = DuckDBTickStreamBuffer(db_path=":memory:", batch_size=2, dry_run=False)
        await adapter.connect()
        async for tick in adapter.stream_ticks():
            buffer.add_tick(tick)
        await adapter.disconnect()
        buffer.flush(force=True)
        return buffer

    db_buf = asyncio.run(produce_and_buffer())
    try:
        assert db_buf.using_memory_fallback is (duckdb_stream.duckdb is None)
        assert db_buf.flushed_count == 3
        df_out = db_buf.read_flushed()
        assert len(df_out) == 3
        assert df_out["ltp"].tolist() == [24500.0, 24505.0, 24510.0]
    finally:
        db_buf.close()

    # 2. Verify DuckDB SQL append path with a stubbed duckdb driver
    executed_sql: List[str] = []
    registered_batches: List[int] = []

    class FakeConn:
        def execute(self, sql: str):
            executed_sql.append(sql.strip())
            return self

        def register(self, _name: str, df) -> None:
            registered_batches.append(len(df))

        def unregister(self, _name: str) -> None:
            pass

        def close(self) -> None:
            pass

    class FakeDuckDB:
        @staticmethod
        def connect(_path: str, read_only: bool = False) -> FakeConn:
            assert read_only is False
            return FakeConn()

    monkeypatch.setattr(duckdb_stream, "duckdb", FakeDuckDB)
    stub_buf = DuckDBTickStreamBuffer(
        db_path=tmp_path / "ticks.duckdb",
        batch_size=2,
        dry_run=False,
    )
    assert stub_buf.add_ticks([
        normalize_tick({"symbol": "NIFTY", "ltp": 24500.0}),
        normalize_tick({"symbol": "NIFTY", "ltp": 24505.0}),
    ]) == 2
    assert stub_buf.using_memory_fallback is False
    assert registered_batches == [2]
    assert any("CREATE TABLE IF NOT EXISTS live_market_ticks" in s for s in executed_sql)
    assert any("INSERT INTO live_market_ticks SELECT * FROM _ws_tick_batch" in s for s in executed_sql)

    # 3. Simulate DuckDB lock/write error -> clean fallback to memory buffer
    locked_buf = DuckDBTickStreamBuffer(
        db_path=tmp_path / "locked.duckdb",
        batch_size=2,
        dry_run=False,
        fallback_to_memory=True,
    )

    def raise_lock(*_args, **_kwargs):
        raise RuntimeError("IO Error: Could not set lock on file")

    monkeypatch.setattr(locked_buf, "_write_batch_duckdb", raise_lock)
    ticks = [
        normalize_tick({"symbol": "BANKNIFTY", "ltp": 52100.0}),
        normalize_tick({"symbol": "BANKNIFTY", "ltp": 52110.0}),
    ]
    assert locked_buf.add_ticks(ticks) == 2
    assert locked_buf.using_memory_fallback is True
    assert "Could not set lock" in (locked_buf.last_error or "")
    assert len(locked_buf.read_flushed()) == 2

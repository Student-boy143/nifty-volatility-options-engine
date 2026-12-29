"""
WebSocket Live Data Adapter for Real-Time Indian Market Feeds.
Provides normalized tick schemas, multi-broker payload normalization (generic, Kite,
Upstox, Dhan), an async feed adapter base class with exponential backoff state
tracking, and a deterministic MockReplayAdapter for offline testing.
"""

from __future__ import annotations

import asyncio
import datetime
import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Mapping, Optional, Sequence

SUPPORTED_PROVIDERS = ("generic", "kite", "upstox", "dhan")


@dataclass(frozen=True)
class NormalizedTick:
    """Canonical normalized market tick across Indian broker WebSocket feeds."""

    symbol: str
    timestamp: datetime.datetime
    ltp: float
    open_interest: int
    volume: int
    bid: float
    ask: float

    def to_dict(self) -> Dict[str, Any]:
        """Return tick fields as a plain dictionary."""
        return asdict(self)


def _safe_float(value: Any, default: float = 0.0, non_negative: bool = True) -> float:
    """Convert value to a finite float, falling back to default for None/NaN/inf/invalid."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    if non_negative and num < 0.0:
        return default
    return num


def _safe_int(value: Any, default: int = 0, non_negative: bool = True) -> int:
    """Convert value to a finite int, falling back to default for None/NaN/inf/invalid."""
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    int_val = int(num)
    if non_negative and int_val < 0:
        return default
    return int_val


def _parse_timestamp(value: Any) -> datetime.datetime:
    """Parse ISO string, epoch seconds/milliseconds, or datetime into naive UTC datetime."""
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            return value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return value

    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        epoch = float(value)
        if epoch > 1e11:  # Milliseconds heuristic
            epoch /= 1000.0
        if epoch >= 0.0:
            try:
                return datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).replace(tzinfo=None)
            except (OverflowError, OSError, ValueError):
                pass

    if isinstance(value, str):
        text = value.strip()
        if text:
            # Handle numeric epoch encoded as string
            try:
                numeric_epoch = float(text)
                return _parse_timestamp(numeric_epoch)
            except ValueError:
                pass
            try:
                parsed = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    return parsed.astimezone(datetime.timezone.utc).replace(tzinfo=None)
                return parsed
            except ValueError:
                pass

    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Return the first non-None value matching any key in keys."""
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _extract_depth_top(depth: Any, side: str, price_keys: Sequence[str]) -> Any:
    """Extract top-of-book price from nested order book depth structures."""
    if not isinstance(depth, Mapping):
        return None
    levels = depth.get(side)
    if isinstance(levels, (list, tuple)) and levels:
        top = levels[0]
        if isinstance(top, Mapping):
            return _first_present(top, price_keys)
    return None


def normalize_tick(payload: Mapping[str, Any], provider: str = "generic") -> NormalizedTick:
    """
    Normalize a raw tick dictionary from generic, Kite, Upstox, or Dhan feeds into NormalizedTick.

    Missing, None, NaN, inf, or unparseable numeric fields safely fall back to 0.0 / 0.
    Raises ValueError if payload is not a mapping or if provider is unsupported.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Tick payload must be a dict/mapping.")

    prov = (provider or "generic").strip().lower()
    if prov not in SUPPORTED_PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'. Expected one of {SUPPORTED_PROVIDERS}.")

    if prov == "kite":
        raw_symbol = _first_present(payload, ("tradingsymbol", "symbol", "instrument_token"))
        raw_ts = _first_present(payload, ("exchange_timestamp", "last_trade_time", "timestamp"))
        raw_ltp = _first_present(payload, ("last_price", "ltp"))
        raw_oi = _first_present(payload, ("oi", "open_interest"))
        raw_vol = _first_present(payload, ("volume_traded", "volume"))
        depth = payload.get("depth")
        raw_bid = _extract_depth_top(depth, "buy", ("price", "bid"))
        if raw_bid is None:
            raw_bid = _first_present(payload, ("bid", "best_bid"))
        raw_ask = _extract_depth_top(depth, "sell", ("price", "ask"))
        if raw_ask is None:
            raw_ask = _first_present(payload, ("ask", "best_ask"))

    elif prov == "upstox":
        ff = payload.get("ff")
        market_ff = ff.get("marketFF") if isinstance(ff, Mapping) else None
        if not isinstance(market_ff, Mapping):
            market_ff = payload.get("marketFF") if isinstance(payload.get("marketFF"), Mapping) else {}
        ltpc = market_ff.get("ltpc") if isinstance(market_ff.get("ltpc"), Mapping) else payload.get("ltpc")
        ltpc_map = ltpc if isinstance(ltpc, Mapping) else {}
        efeed = market_ff.get("eFeedDetails") if isinstance(market_ff.get("eFeedDetails"), Mapping) else {}
        mlevel = market_ff.get("marketLevel") if isinstance(market_ff.get("marketLevel"), Mapping) else {}
        quotes = mlevel.get("bidAskQuote")

        raw_symbol = _first_present(payload, ("instrument_key", "symbol", "trading_symbol"))
        raw_ts = _first_present(ltpc_map, ("ltt", "timestamp")) or _first_present(
            payload, ("currentTs", "timestamp", "ltt")
        )
        raw_ltp = _first_present(ltpc_map, ("ltp", "last_price")) or _first_present(
            payload, ("ltp", "last_price")
        )
        raw_oi = _first_present(efeed, ("oi", "open_interest")) or _first_present(
            payload, ("oi", "open_interest")
        )
        raw_vol = _first_present(efeed, ("vtt", "volume")) or _first_present(
            payload, ("vtt", "volume")
        )

        raw_bid = None
        raw_ask = None
        if isinstance(quotes, (list, tuple)) and quotes and isinstance(quotes[0], Mapping):
            raw_bid = _first_present(quotes[0], ("bidP", "bid", "price"))
            raw_ask = _first_present(quotes[0], ("askP", "ask", "price"))
        if raw_bid is None:
            raw_bid = _first_present(payload, ("bid", "bidP", "best_bid"))
        if raw_ask is None:
            raw_ask = _first_present(payload, ("ask", "askP", "best_ask"))

    elif prov == "dhan":
        raw_symbol = _first_present(payload, ("symbol", "trading_symbol", "security_id", "securityId"))
        raw_ts = _first_present(payload, ("LTT", "ltt", "exchange_time", "timestamp"))
        raw_ltp = _first_present(payload, ("LTP", "ltp", "last_price"))
        raw_oi = _first_present(payload, ("OI", "open_interest", "oi"))
        raw_vol = _first_present(payload, ("volume", "vol", "total_traded_volume"))
        depth = payload.get("depth")
        raw_bid = _first_present(payload, ("best_bid_price", "bid", "bid_price"))
        if raw_bid is None:
            raw_bid = _extract_depth_top(depth, "buy", ("price", "bid"))
        raw_ask = _first_present(payload, ("best_ask_price", "ask", "ask_price"))
        if raw_ask is None:
            raw_ask = _extract_depth_top(depth, "sell", ("price", "ask"))

    else:  # generic
        raw_symbol = _first_present(payload, ("symbol", "tradingsymbol", "instrument_key", "ticker"))
        raw_ts = _first_present(payload, ("timestamp", "ts", "exchange_timestamp", "last_trade_time"))
        raw_ltp = _first_present(payload, ("ltp", "last_price", "last_traded_price", "price"))
        raw_oi = _first_present(payload, ("open_interest", "oi"))
        raw_vol = _first_present(payload, ("volume", "volume_traded", "vol", "vtt"))
        depth = payload.get("depth")
        raw_bid = _first_present(payload, ("bid", "best_bid", "bid_price"))
        if raw_bid is None:
            raw_bid = _extract_depth_top(depth, "buy", ("price", "bid"))
        raw_ask = _first_present(payload, ("ask", "best_ask", "ask_price"))
        if raw_ask is None:
            raw_ask = _extract_depth_top(depth, "sell", ("price", "ask"))

    symbol_str = str(raw_symbol).strip() if raw_symbol is not None else ""
    if not symbol_str:
        symbol_str = "UNKNOWN"

    return NormalizedTick(
        symbol=symbol_str,
        timestamp=_parse_timestamp(raw_ts),
        ltp=_safe_float(raw_ltp, default=0.0),
        open_interest=_safe_int(raw_oi, default=0),
        volume=_safe_int(raw_vol, default=0),
        bid=_safe_float(raw_bid, default=0.0),
        ask=_safe_float(raw_ask, default=0.0),
    )


class BaseFeedAdapter(ABC):
    """
    Async WebSocket feed adapter interface with exponential reconnect/backoff state tracking.
    """

    def __init__(
        self,
        symbols: Optional[Sequence[str]] = None,
        provider: str = "generic",
        initial_backoff: float = 1.0,
        max_backoff: float = 60.0,
        backoff_factor: float = 2.0,
        max_retries: int = 5,
    ) -> None:
        self.symbols = list(symbols) if symbols is not None else []
        self.provider = provider
        self.initial_backoff = max(0.0, float(initial_backoff))
        self.max_backoff = max(self.initial_backoff, float(max_backoff))
        self.backoff_factor = max(1.0, float(backoff_factor))
        self.max_retries = max(0, int(max_retries))

        self.connected: bool = False
        self.retry_count: int = 0
        self.current_backoff: float = 0.0
        self.last_error: Optional[str] = None

    @property
    def can_retry(self) -> bool:
        """Whether another reconnect attempt is permitted under max_retries."""
        return self.retry_count < self.max_retries

    def record_failure(self, error: Optional[Any] = None) -> float:
        """
        Record a connection or stream failure and compute the next exponential backoff delay.
        """
        delay = min(
            self.max_backoff,
            self.initial_backoff * (self.backoff_factor ** self.retry_count),
        )
        self.retry_count += 1
        self.current_backoff = delay
        self.connected = False
        self.last_error = str(error) if error is not None else None
        return delay

    def reset_backoff(self) -> None:
        """Reset retry count, backoff delay, and last error after a healthy connection."""
        self.retry_count = 0
        self.current_backoff = 0.0
        self.last_error = None

    @abstractmethod
    async def connect(self) -> None:
        """Establish connection and subscribe to configured symbols."""

    @abstractmethod
    async def disconnect(self) -> None:
        """Close the feed connection cleanly."""

    @abstractmethod
    async def stream_ticks(self) -> AsyncIterator[NormalizedTick]:
        """Yield NormalizedTick instances from the live or replayed stream."""
        if False:  # pragma: no cover - async generator typing anchor
            yield  # type: ignore[misc]

    async def stream_with_reconnect(
        self,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> AsyncIterator[NormalizedTick]:
        """
        Connect and stream ticks, retrying with exponential backoff on transient failures.
        """
        while True:
            try:
                await self.connect()
                self.reset_backoff()
                async for tick in self.stream_ticks():
                    yield tick
                return
            except asyncio.CancelledError:
                await self.disconnect()
                raise
            except Exception as exc:
                if not self.can_retry:
                    self.record_failure(exc)
                    raise
                delay = self.record_failure(exc)
                await sleep_fn(delay)
            finally:
                if self.connected:
                    await self.disconnect()


class MockReplayAdapter(BaseFeedAdapter):
    """
    Deterministic offline feed adapter that replays raw payloads or synthetic Indian market ticks.
    """

    def __init__(
        self,
        symbols: Sequence[str] = ("NIFTY", "BANKNIFTY"),
        provider: str = "generic",
        payloads: Optional[Sequence[Any]] = None,
        num_ticks: int = 10,
        tick_interval: float = 0.0,
        fail_attempts: int = 0,
        initial_backoff: float = 1.0,
        max_backoff: float = 60.0,
        backoff_factor: float = 2.0,
        max_retries: int = 5,
    ) -> None:
        super().__init__(
            symbols=symbols,
            provider=provider,
            initial_backoff=initial_backoff,
            max_backoff=max_backoff,
            backoff_factor=backoff_factor,
            max_retries=max_retries,
        )
        self.payloads = list(payloads) if payloads is not None else None
        self.num_ticks = max(0, int(num_ticks))
        self.tick_interval = max(0.0, float(tick_interval))
        self.fail_attempts = max(0, int(fail_attempts))
        self._connect_calls = 0

    async def connect(self) -> None:
        self._connect_calls += 1
        if self._connect_calls <= self.fail_attempts:
            raise ConnectionError(f"Simulated connection failure #{self._connect_calls}")
        self.connected = True

    async def disconnect(self) -> None:
        self.connected = False

    async def stream_ticks(self) -> AsyncIterator[NormalizedTick]:
        if not self.connected:
            raise RuntimeError("Adapter must be connected before streaming ticks.")

        if self.payloads is not None:
            for item in self.payloads:
                if not self.connected:
                    break
                if self.tick_interval > 0.0:
                    await asyncio.sleep(self.tick_interval)
                if isinstance(item, NormalizedTick):
                    yield item
                else:
                    yield normalize_tick(item, provider=self.provider)
            return

        active_symbols = self.symbols or ["NIFTY"]
        base_time = datetime.datetime(2026, 1, 15, 9, 15, 0)
        for idx in range(self.num_ticks):
            if not self.connected:
                break
            if self.tick_interval > 0.0:
                await asyncio.sleep(self.tick_interval)

            sym = active_symbols[idx % len(active_symbols)]
            base_price = 52000.0 if "BANK" in sym.upper() else (24500.0 if "NIFTY" in sym.upper() else 1500.0)
            ltp = round(base_price + (idx * 2.5), 2)
            spread = 0.5
            yield NormalizedTick(
                symbol=sym,
                timestamp=base_time + datetime.timedelta(seconds=idx),
                ltp=ltp,
                open_interest=100000 + (idx * 250),
                volume=5000 + (idx * 100),
                bid=round(ltp - spread, 2),
                ask=round(ltp + spread, 2),
            )

"""
Portfolio Margin & Dynamic Delta-Hedging Backtester for Short Strangle Positions.
Evaluates individual strangle position risk triggers and runs deterministic step-over-step backtests.
"""

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import pandas as pd

_REQUIRED_SNAPSHOT_FIELDS = (
    "spot",
    "call_premium",
    "put_premium",
    "call_delta",
    "put_delta",
)


def _to_finite_float(value: Any) -> Optional[float]:
    """Convert value to a finite float, returning None for None/NaN/inf."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def evaluate_strangle_position(
    entry_premium: float,
    current_premium: float,
    call_delta: float,
    put_delta: float,
    stop_loss_multiple: float = 2.0,
    max_abs_delta: float = 0.30,
) -> Dict[str, Any]:
    """
    Evaluate a short strangle position for unrealized P&L, net delta, stop-loss, and delta-hedge triggers.

    A short strangle collects `entry_premium` upfront and incurs an unrealized loss when
    `current_premium` rises above `entry_premium`. Stop-loss triggers when loss >=
    `stop_loss_multiple * entry_premium` (for positive `entry_premium` and `stop_loss_multiple`).
    Delta hedging triggers when `abs(net_delta) >= max_abs_delta` (for positive `max_abs_delta`).
    """
    entry_val = _to_finite_float(entry_premium)
    current_val = _to_finite_float(current_premium)
    ce_delta = _to_finite_float(call_delta)
    pe_delta = _to_finite_float(put_delta)
    sl_mult = _to_finite_float(stop_loss_multiple)
    delta_limit = _to_finite_float(max_abs_delta)

    if entry_val is None or current_val is None:
        unrealized_pnl = 0.0
        should_stop_loss = False
    else:
        unrealized_pnl = round(entry_val - current_val, 4)
        loss = -unrealized_pnl
        should_stop_loss = bool(
            entry_val > 0.0
            and sl_mult is not None
            and sl_mult > 0.0
            and loss >= round(sl_mult * entry_val, 4)
        )

    if ce_delta is None or pe_delta is None:
        net_delta = 0.0
        should_hedge_delta = False
    else:
        net_delta = round(ce_delta + pe_delta, 4)
        should_hedge_delta = bool(
            delta_limit is not None
            and delta_limit > 0.0
            and abs(net_delta) >= delta_limit
        )

    return {
        "unrealized_pnl": unrealized_pnl,
        "net_delta": net_delta,
        "should_stop_loss": should_stop_loss,
        "should_hedge_delta": should_hedge_delta,
    }


def _normalize_snapshots(
    snapshots: Union[pd.DataFrame, Sequence[Mapping[str, Any]]],
) -> List[Mapping[str, Any]]:
    """Validate and convert snapshot DataFrame or sequence into a list of mappings."""
    if isinstance(snapshots, pd.DataFrame):
        if snapshots.empty:
            return []
        missing = [col for col in _REQUIRED_SNAPSHOT_FIELDS if col not in snapshots.columns]
        if missing:
            raise ValueError(f"Missing required snapshot columns: {missing}")
        return snapshots.to_dict(orient="records")

    records = list(snapshots)
    if not records:
        return []
    for idx, row in enumerate(records):
        missing = [col for col in _REQUIRED_SNAPSHOT_FIELDS if col not in row]
        if missing:
            raise ValueError(f"Snapshot at index {idx} missing required fields: {missing}")
    return records


def run_strangle_backtest(
    snapshots: Union[pd.DataFrame, Sequence[Mapping[str, Any]]],
    stop_loss_multiple: float = 2.0,
    max_abs_delta: float = 0.30,
) -> Dict[str, Any]:
    """
    Run a deterministic step-over-step short strangle backtest with dynamic delta hedging
    and portfolio margin tracking.

    Step 0 establishes the short strangle entry credit (`call_premium + put_premium`).
    Each subsequent step marks any active underlying delta-hedge position against the spot move,
    evaluates stop-loss (closing the position) and residual net-delta drift (rebalancing the
    underlying hedge), and tracks realized/unrealized/cumulative P&L and peak-to-trough drawdown.
    """
    records = _normalize_snapshots(snapshots)
    if not records:
        return {
            "entry_premium": 0.0,
            "total_pnl": 0.0,
            "realized_pnl": 0.0,
            "unrealized_pnl": 0.0,
            "max_drawdown": 0.0,
            "max_margin_required": 0.0,
            "avg_margin_required": 0.0,
            "return_on_margin_pct": 0.0,
            "num_steps": 0,
            "stop_loss_triggered": False,
            "delta_hedge_count": 0,
            "final_event": "empty",
            "steps": [],
        }

    first = records[0]
    first_call = _to_finite_float(first.get("call_premium"))
    first_put = _to_finite_float(first.get("put_premium"))
    entry_premium = (
        round(first_call + first_put, 4)
        if first_call is not None and first_put is not None
        else 0.0
    )

    realized_pnl = 0.0
    hedge_units = 0.0
    prev_spot = _to_finite_float(first.get("spot"))
    peak_pnl = 0.0
    max_drawdown = 0.0
    delta_hedge_count = 0
    stop_loss_triggered = False
    margins: List[float] = []
    steps: List[Dict[str, Any]] = []
    delta_limit = _to_finite_float(max_abs_delta)

    for idx, row in enumerate(records):
        spot = _to_finite_float(row.get("spot"))
        call_prem = _to_finite_float(row.get("call_premium"))
        put_prem = _to_finite_float(row.get("put_premium"))
        call_delta = _to_finite_float(row.get("call_delta"))
        put_delta = _to_finite_float(row.get("put_delta"))
        margin = _to_finite_float(row.get("margin_required"))
        margin_val = round(max(0.0, margin), 4) if margin is not None else 0.0
        margins.append(margin_val)

        if idx > 0 and spot is not None and prev_spot is not None:
            realized_pnl += hedge_units * (spot - prev_spot)
        if spot is not None:
            prev_spot = spot

        current_premium = (
            call_prem + put_prem
            if call_prem is not None and put_prem is not None
            else float("nan")
        )
        pos_eval = evaluate_strangle_position(
            entry_premium=entry_premium,
            current_premium=current_premium,
            call_delta=call_delta if call_delta is not None else float("nan"),
            put_delta=put_delta if put_delta is not None else float("nan"),
            stop_loss_multiple=stop_loss_multiple,
            max_abs_delta=max_abs_delta,
        )

        net_delta = pos_eval["net_delta"]
        residual_delta = round(net_delta - hedge_units, 4)
        should_rehedge = bool(
            delta_limit is not None
            and delta_limit > 0.0
            and call_delta is not None
            and put_delta is not None
            and abs(residual_delta) >= delta_limit
        )

        if pos_eval["should_stop_loss"]:
            event = "stop_loss"
            realized_pnl += pos_eval["unrealized_pnl"]
            unrealized_pnl = 0.0
            hedge_units = 0.0
            stop_loss_triggered = True
        elif should_rehedge:
            event = "delta_hedge"
            hedge_units = net_delta
            delta_hedge_count += 1
            unrealized_pnl = pos_eval["unrealized_pnl"]
        else:
            event = "hold"
            unrealized_pnl = pos_eval["unrealized_pnl"]

        cumulative_pnl = round(realized_pnl + unrealized_pnl, 4)
        peak_pnl = max(peak_pnl, cumulative_pnl)
        drawdown = round(peak_pnl - cumulative_pnl, 4)
        max_drawdown = max(max_drawdown, drawdown)

        steps.append({
            "step": idx,
            "spot": round(spot, 4) if spot is not None else None,
            "current_premium": round(current_premium, 4) if math.isfinite(current_premium) else None,
            "net_delta": net_delta,
            "hedge_units": round(hedge_units, 4),
            "unrealized_pnl": round(unrealized_pnl, 4),
            "realized_pnl": round(realized_pnl, 4),
            "cumulative_pnl": cumulative_pnl,
            "drawdown": drawdown,
            "margin_required": margin_val,
            "event": event,
        })

        if stop_loss_triggered:
            break

    final_step = steps[-1]
    total_pnl = final_step["cumulative_pnl"]
    max_margin = round(max(margins), 4) if margins else 0.0
    avg_margin = round(sum(margins) / len(margins), 4) if margins else 0.0
    return_on_margin_pct = (
        round((total_pnl / max_margin) * 100.0, 4)
        if max_margin > 0.0
        else 0.0
    )

    return {
        "entry_premium": entry_premium,
        "total_pnl": total_pnl,
        "realized_pnl": final_step["realized_pnl"],
        "unrealized_pnl": final_step["unrealized_pnl"],
        "max_drawdown": round(max_drawdown, 4),
        "max_margin_required": max_margin,
        "avg_margin_required": avg_margin,
        "return_on_margin_pct": return_on_margin_pct,
        "num_steps": len(steps),
        "stop_loss_triggered": stop_loss_triggered,
        "delta_hedge_count": delta_hedge_count,
        "final_event": final_step["event"],
        "steps": steps,
    }


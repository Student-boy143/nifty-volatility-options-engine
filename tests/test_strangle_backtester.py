"""
Unit tests for Portfolio Margin & Dynamic Delta-Hedging Strangle Backtester.
"""

import numpy as np
import pandas as pd
import pytest

from src.module_options.strangle_backtester import (
    evaluate_strangle_position,
    run_strangle_backtest,
)


def test_evaluate_profitable_and_losing_positions():
    # Profitable decay: collected 150, current value 60 -> +90 unrealized profit
    prof = evaluate_strangle_position(
        entry_premium=150.0,
        current_premium=60.0,
        call_delta=0.14,
        put_delta=-0.16,
    )
    assert prof["unrealized_pnl"] == 90.0
    assert prof["net_delta"] == -0.02
    assert prof["should_stop_loss"] is False
    assert prof["should_hedge_delta"] is False

    # Losing position below 200% threshold: collected 100, current 250 -> -150 loss (< 200)
    losing = evaluate_strangle_position(
        entry_premium=100.0,
        current_premium=250.0,
        call_delta=0.25,
        put_delta=-0.08,
    )
    assert losing["unrealized_pnl"] == -150.0
    assert losing["net_delta"] == 0.17
    assert losing["should_stop_loss"] is False
    assert losing["should_hedge_delta"] is False


def test_evaluate_stop_loss_boundaries():
    # Just below 200% stop loss: loss = 199.99 on 100 entry
    below = evaluate_strangle_position(
        entry_premium=100.0,
        current_premium=299.99,
        call_delta=0.20,
        put_delta=-0.10,
    )
    assert below["unrealized_pnl"] == -199.99
    assert below["should_stop_loss"] is False

    # Exact 200% stop loss boundary: loss = 200.0 on 100 entry
    exact = evaluate_strangle_position(
        entry_premium=100.0,
        current_premium=300.0,
        call_delta=0.20,
        put_delta=-0.10,
    )
    assert exact["unrealized_pnl"] == -200.0
    assert exact["should_stop_loss"] is True

    # Above 200% stop loss and custom stop_loss_multiple
    above = evaluate_strangle_position(
        entry_premium=100.0,
        current_premium=350.0,
        call_delta=0.20,
        put_delta=-0.10,
    )
    assert above["should_stop_loss"] is True

    custom = evaluate_strangle_position(
        entry_premium=100.0,
        current_premium=250.0,
        call_delta=0.15,
        put_delta=-0.15,
        stop_loss_multiple=1.5,
    )
    assert custom["should_stop_loss"] is True


def test_evaluate_delta_neutrality_and_hedge_boundaries():
    # Neutral: +0.15 and -0.15 -> net 0.0
    neutral = evaluate_strangle_position(100.0, 90.0, 0.15, -0.15)
    assert neutral["net_delta"] == 0.0
    assert neutral["should_hedge_delta"] is False

    # Just below 0.30 boundary
    below = evaluate_strangle_position(100.0, 100.0, 0.44, -0.15)
    assert below["net_delta"] == 0.29
    assert below["should_hedge_delta"] is False

    # Exact +0.30 boundary
    exact_pos = evaluate_strangle_position(100.0, 100.0, 0.45, -0.15)
    assert exact_pos["net_delta"] == 0.30
    assert exact_pos["should_hedge_delta"] is True

    # Exact -0.30 boundary (put-side drift)
    exact_neg = evaluate_strangle_position(100.0, 100.0, 0.10, -0.40)
    assert exact_neg["net_delta"] == -0.30
    assert exact_neg["should_hedge_delta"] is True

    # Custom max_abs_delta
    custom = evaluate_strangle_position(100.0, 100.0, 0.35, -0.15, max_abs_delta=0.15)
    assert custom["net_delta"] == 0.20
    assert custom["should_hedge_delta"] is True


def test_evaluate_edge_cases_zero_negative_and_nan():
    # Zero entry premium should not divide by zero or false-trigger stop loss
    zero_entry = evaluate_strangle_position(0.0, 50.0, 0.15, -0.15)
    assert zero_entry["unrealized_pnl"] == -50.0
    assert zero_entry["should_stop_loss"] is False

    # Negative entry premium should safely skip stop-loss multiple trigger
    neg_entry = evaluate_strangle_position(-10.0, 20.0, 0.15, -0.15)
    assert neg_entry["unrealized_pnl"] == -30.0
    assert neg_entry["should_stop_loss"] is False

    # NaN / None safety
    nan_inputs = evaluate_strangle_position(float("nan"), 100.0, np.nan, -0.15)
    assert nan_inputs["unrealized_pnl"] == 0.0
    assert nan_inputs["net_delta"] == 0.0
    assert nan_inputs["should_stop_loss"] is False
    assert nan_inputs["should_hedge_delta"] is False

    none_inputs = evaluate_strangle_position(100.0, None, 0.15, None)  # type: ignore[arg-type]
    assert none_inputs["unrealized_pnl"] == 0.0
    assert none_inputs["net_delta"] == 0.0
    assert none_inputs["should_stop_loss"] is False
    assert none_inputs["should_hedge_delta"] is False


def test_backtest_profitable_decay_and_margin_metrics():
    df = pd.DataFrame([
        {"spot": 24500.0, "call_premium": 80.0, "put_premium": 70.0, "call_delta": 0.15, "put_delta": -0.15, "margin_required": 120000.0},
        {"spot": 24520.0, "call_premium": 65.0, "put_premium": 55.0, "call_delta": 0.16, "put_delta": -0.14, "margin_required": 120000.0},
        {"spot": 24510.0, "call_premium": 40.0, "put_premium": 35.0, "call_delta": 0.12, "put_delta": -0.12, "margin_required": 115000.0},
    ])

    result = run_strangle_backtest(df)
    assert result["entry_premium"] == 150.0
    assert result["num_steps"] == 3
    assert result["realized_pnl"] == 0.0
    assert result["unrealized_pnl"] == 75.0
    assert result["total_pnl"] == 75.0
    assert result["max_drawdown"] == 0.0
    assert result["max_margin_required"] == 120000.0
    assert result["return_on_margin_pct"] == round((75.0 / 120000.0) * 100.0, 4)
    assert result["stop_loss_triggered"] is False
    assert result["delta_hedge_count"] == 0
    assert result["final_event"] == "hold"
    assert [s["event"] for s in result["steps"]] == ["hold", "hold", "hold"]


def test_backtest_dynamic_delta_hedging_and_drawdown():
    snapshots = [
        {"spot": 24500.0, "call_premium": 80.0, "put_premium": 70.0, "call_delta": 0.15, "put_delta": -0.15, "margin_required": 120000.0},
        # Step 1: theta profit (+40 -> peak_pnl = 40)
        {"spot": 24600.0, "call_premium": 70.0, "put_premium": 40.0, "call_delta": 0.22, "put_delta": -0.10, "margin_required": 122000.0},
        # Step 2: delta breaches >= 0.30 (net_delta = 0.40), unrealized = -30, drawdown = 40 - (-30) = 70
        {"spot": 24900.0, "call_premium": 160.0, "put_premium": 20.0, "call_delta": 0.45, "put_delta": -0.05, "margin_required": 140000.0},
        # Step 3: spot up +100 -> hedge (+0.40 * 100 = +40 realized); residual delta 0.08 -> hold; cumulative = 40 - 75 = -35, drawdown = 75
        {"spot": 25000.0, "call_premium": 210.0, "put_premium": 15.0, "call_delta": 0.52, "put_delta": -0.04, "margin_required": 145000.0},
        # Step 4: spot cools back, option decays -> unrealized = +10, realized = +40 -> cumulative = +50
        {"spot": 25000.0, "call_premium": 125.0, "put_premium": 15.0, "call_delta": 0.48, "put_delta": -0.04, "margin_required": 135000.0},
    ]

    result = run_strangle_backtest(snapshots)
    assert result["num_steps"] == 5
    assert result["delta_hedge_count"] == 1
    assert result["stop_loss_triggered"] is False
    assert result["realized_pnl"] == 40.0
    assert result["unrealized_pnl"] == 10.0
    assert result["total_pnl"] == 50.0
    assert result["max_drawdown"] == 75.0
    assert result["max_margin_required"] == 145000.0
    assert [s["event"] for s in result["steps"]] == [
        "hold",
        "hold",
        "delta_hedge",
        "hold",
        "hold",
    ]


def test_backtest_stop_loss_exits_early():
    snapshots = [
        {"spot": 24500.0, "call_premium": 50.0, "put_premium": 50.0, "call_delta": 0.15, "put_delta": -0.15},
        {"spot": 24800.0, "call_premium": 160.0, "put_premium": 20.0, "call_delta": 0.35, "put_delta": -0.10},
        # Loss = 300 - 100 = 200 >= 2.0 * 100 -> stop_loss! Should exit before step 3
        {"spot": 25200.0, "call_premium": 290.0, "put_premium": 10.0, "call_delta": 0.65, "put_delta": -0.02},
        {"spot": 25500.0, "call_premium": 450.0, "put_premium": 5.0, "call_delta": 0.85, "put_delta": -0.01},
    ]

    result = run_strangle_backtest(snapshots)
    assert result["stop_loss_triggered"] is True
    assert result["num_steps"] == 3
    assert result["final_event"] == "stop_loss"
    assert result["unrealized_pnl"] == 0.0
    assert result["realized_pnl"] == -200.0
    assert result["total_pnl"] == -200.0
    assert result["max_drawdown"] == 200.0
    assert result["max_margin_required"] == 0.0
    assert result["return_on_margin_pct"] == 0.0


def test_backtest_empty_and_zero_entry_edge_cases():
    empty_df_res = run_strangle_backtest(pd.DataFrame())
    assert empty_df_res["num_steps"] == 0
    assert empty_df_res["total_pnl"] == 0.0
    assert empty_df_res["max_drawdown"] == 0.0
    assert empty_df_res["final_event"] == "empty"
    assert empty_df_res["steps"] == []

    empty_list_res = run_strangle_backtest([])
    assert empty_list_res["num_steps"] == 0
    assert empty_list_res["steps"] == []

    zero_entry_res = run_strangle_backtest([
        {"spot": 24500.0, "call_premium": 0.0, "put_premium": 0.0, "call_delta": 0.15, "put_delta": -0.15},
        {"spot": 24550.0, "call_premium": 25.0, "put_premium": 0.0, "call_delta": 0.20, "put_delta": -0.10},
    ])
    assert zero_entry_res["entry_premium"] == 0.0
    assert zero_entry_res["stop_loss_triggered"] is False
    assert zero_entry_res["total_pnl"] == -25.0
    assert zero_entry_res["max_drawdown"] == 25.0

    with pytest.raises(ValueError, match="Missing required snapshot columns"):
        run_strangle_backtest(pd.DataFrame([{"spot": 24500.0}]))


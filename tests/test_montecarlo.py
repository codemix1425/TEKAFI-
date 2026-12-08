"""Monte Carlo through the engine: wallet at t, pending periods, history, no-exhaustion paths."""
from datetime import timedelta

import numpy as np
import pandas as pd

from takfi.catalog import Addon, Plan
from takfi.decision import montecarlo as mc

T0 = pd.Timestamp("2027-01-01")
GB = 1024


def plan(general_gb=1, social_gb=1, fallback=True):
    return Plan(plan_id="p", name="p", general_gb=general_gb, social_gb=social_gb, price_halala=100, source_id="t",
                cycle_days=30, social_fallback_to_general=fallback)


def grants(extra=()):
    rows = [("g1", "plan", "general", GB, T0, T0 + timedelta(days=30)),
            ("g2", "plan", "social", GB, T0, T0 + timedelta(days=30)), *extra]
    return pd.DataFrame(rows, columns=["grant_id", "source", "kind", "initial_mb", "starts_at", "expires_at"])


def debits(rows):
    return pd.DataFrame(rows, columns=["grant_id", "period_start", "mb", "record_available_at"])


def test_wallet_at_t_counts_only_debits_that_arrived_and_includes_active_addons():
    addon = ("g3", "addon", "general", 2 * GB, T0 + timedelta(days=2), T0 + timedelta(days=9))
    expired = ("g4", "addon", "general", 5 * GB, T0 - timedelta(days=9), T0 + timedelta(days=1))
    d = debits([("g1", T0, 100, T0 + timedelta(hours=7)), ("g1", T0 + timedelta(hours=6), 50, T0 + timedelta(days=5))])
    t = T0 + timedelta(days=3)
    w = mc.wallet_at(plan(), grants([addon, expired]), d, t)
    assert w.balance_mb("general", t.to_pydatetime()) == GB - 100 + 2 * GB  # late debit not known yet, expired add-on gone
    exact = mc.wallet_at(plan(), grants([addon, expired]), d, t, arrived_only=False)
    assert exact.balance_mb("general", t.to_pydatetime()) == GB - 150 + 2 * GB


def test_paths_that_never_exhaust_are_reported_as_no_exhaustion():
    w = mc.wallet_at(plan(), grants(), debits([]), T0)
    times = [(T0 + i * mc.H).to_pydatetime() for i in range(8)]
    paths = np.zeros((5, 8, 2)) + [10, 10]
    exhaust, deficit = mc.run_paths(w, times, paths, T0)
    assert np.isinf(exhaust).all() and (deficit == 0).all()
    p = mc.Paths(exhaust, deficit, paths.sum(axis=(1, 2)), 10)
    assert p.p_exhaust == 0 and np.isinf(p.quantile_hours(0.5))


def test_social_overflow_uses_general_and_triggers_exhaustion_through_the_engine():
    w = mc.wallet_at(plan(1, 1, fallback=True), grants(), debits([]), T0)
    times = [(T0 + i * mc.H).to_pydatetime() for i in range(4)]
    paths = np.array([[[0, 700]] * 4])  # social only: 2800 MB, social quota 1024 then general 1024
    exhaust, deficit = mc.run_paths(w, times, paths, T0)
    assert exhaust[0] == 12 and deficit[0] == 2800 - 2 * GB
    w = mc.wallet_at(plan(1, 1, fallback=False), grants(), debits([]), T0)
    exhaust, deficit = mc.run_paths(w, times, paths, T0)
    assert exhaust[0] == 6  # without fallback an empty social quota is the shortage


def _records(n_days, censor_day=None, missing_day=None):
    t = pd.date_range(T0, periods=4 * n_days, freq="6h")
    rec = pd.DataFrame({"period_start": t, "general_used_mb": 100.0, "social_used_mb": 50.0,
                        "general_balance_mb": 5000.0, "social_balance_mb": 5000.0, "record_available_at": t + mc.H})
    if censor_day is not None:
        rec.loc[4 * censor_day + 2, "general_balance_mb"] = 0.0
    if missing_day is not None:
        rec.loc[4 * missing_day + 1, ["general_used_mb", "social_used_mb"]] = np.nan
        rec.loc[4 * missing_day + 1, "record_available_at"] = pd.NaT
    return rec


def test_history_uses_only_fully_observed_uncensored_days():
    rec = _records(30, censor_day=10, missing_day=20)
    t = T0 + timedelta(days=30)
    days, valid = mc.history_days(rec, t, fallback=True)
    assert valid.sum() == 26  # 28 days minus the censored and the missing one (the last day arrived by t)
    assert np.allclose(days[valid][:, :, 0], 100) and np.allclose(days[valid][:, :, 1], 50)


def test_too_little_history_gives_no_paths_and_paths_have_the_right_shape():
    days, valid = mc.history_days(_records(2), T0 + timedelta(days=2), True)
    assert mc.sample_paths(days, valid, 10, 5, np.random.default_rng(0)) is None
    days, valid = mc.history_days(_records(20), T0 + timedelta(days=20), True)
    p = mc.sample_paths(days, valid, 37, 7, np.random.default_rng(0))
    assert p.shape == (7, 37, 2)


def test_pending_periods_are_the_late_ones_of_this_cycle():
    rec = _records(3)
    t = T0 + timedelta(days=3)
    rec.loc[rec.index[-1], "record_available_at"] = t + timedelta(hours=5)  # late
    assert mc.pending_periods(rec, T0, t) == [rec.period_start.iloc[-1]]


def addon(gb=2, days=30):
    return Addon(addon_id="a", name="a", general_gb=gb, social_gb=0, price_halala=500, source_id="t",
                 validity_days=days, includes_minutes=False)


def _days(levels):
    """28 history days whose total per period follows `levels` (one value per day)."""
    days = np.zeros((28, 4, 2))
    days[:, :, 0] = np.asarray(levels, float)[:, None]
    return days, np.ones(28, dtype=bool)


def test_change_detection_and_adaptive_regimes():
    days, valid = _days([100] * 28)
    days[:, :, 0] *= 1 + 0.05 * np.sin(np.arange(28))[:, None]
    assert mc.detect_change(days, valid)[0] is None
    assert mc.day_weights(days, valid, "adaptive")[1] == "stable"
    days, valid = _days([100] * 18 + [400] * 10)  # settled shift: only the new days are drawn
    start, stat = mc.detect_change(days, valid)
    assert start == 18 and stat >= mc.CHANGE_T
    w, regime = mc.day_weights(days, valid, "adaptive")
    assert regime == "shift" and (w[:18] == 0).all() and (w[18:] > 0).all()
    days, valid = _days([100] * 25 + [400] * 3)  # recent change: half new, half old
    w, regime = mc.day_weights(days, valid, "adaptive")
    assert regime == "uncertain" and np.isclose(w[25:].sum(), 0.5) and np.isclose(w[:25].sum(), 0.5)


def test_window_strategy_draws_only_recent_days():
    days, valid = _days(list(range(28)))
    w, _ = mc.day_weights(days, valid, "window7")
    assert (w[:21] == 0).all() and (w[21:] == 1).all()
    p = mc.sample_paths(days, valid, 40, 50, np.random.default_rng(0), w)
    assert p[:, :, 0].min() >= 21
    valid[25:] = False  # recent days not arrived yet: the window is the last 7 VALID days
    w, _ = mc.day_weights(days, valid, "window7")
    assert (np.flatnonzero(w) == np.arange(18, 25)).all()


def test_shortage_counts_from_t_purchases_and_reduction_through_the_engine():
    t = T0 + 2 * mc.H
    w = mc.wallet_at(plan(1, 1), grants(), debits([]), t)
    times = [(T0 + i * mc.H).to_pydatetime() for i in range(6)]  # 2 pending periods, then 4 future ones
    paths = np.array([[[600, 0]] * 6])
    exhaust, deficit = mc.run_paths(w, times, paths, t)
    # pending periods drain the 1024 MB (their 176 MB shortage already happened and is not counted)
    assert exhaust[0] == 0 and deficit[0] == 4 * 600
    _, deficit = mc.run_paths(w, times, paths, t, purchases=(addon(2),))  # bought at t: serves the future only
    assert deficit[0] == 4 * 600 - 2 * GB
    _, deficit = mc.run_paths(w, times, paths, t, reduce=1.0)
    assert deficit[0] == 0


def _truth(n, g_mb):
    t = pd.date_range(T0, periods=n, freq="6h")
    return pd.DataFrame({"period_start": t, "general_demand_mb": g_mb, "social_demand_mb": 0})


def test_truth_replay_wait_policy_pays_only_when_the_balance_runs_out():
    a = addon(5)
    ample = mc.truth_replay(plan(1, 1), grants(), debits([]), _truth(8, 50), T0, T0 + timedelta(days=30),
                            buy_on_exhaustion=(a,))
    assert not ample["paid_later"] and ample["deficit_mb"] == 0
    short = mc.truth_replay(plan(1, 1), grants(), debits([]), _truth(8, 400), T0, T0 + timedelta(days=30),
                            buy_on_exhaustion=(a,))
    assert short["paid_later"] and short["exhaust_hours"] == 12
    assert short["deficit_mb"] == 3 * 400 - GB  # only the exhausting period is short, the add-on covers the rest
    now = mc.truth_replay(plan(1, 1), grants(), debits([]), _truth(8, 400), T0, T0 + timedelta(days=30), (a,))
    assert now["deficit_mb"] == 0


def test_cold_start_uses_same_plan_train_customers_days_before_t_only():
    rows = []
    for c, plan_id, level in (("D1", "p", 100), ("D2", "p", 1000), ("D3", "q", 50), ("SELF", "p", 7)):
        t = pd.date_range(T0, periods=4 * 20, freq="6h")
        rows.append(pd.DataFrame({"customer_id": c, "period_start": t, "general_used_mb": float(level),
                                  "social_used_mb": 0.0, "general_balance_mb": 5000.0, "social_balance_mb": 5000.0,
                                  "record_available_at": t + mc.H}))
    rec = pd.concat(rows, ignore_index=True)
    plan_of = {"D1": "p", "D2": "p", "D3": "q", "SELF": "p"}
    pool = mc.build_donor_pool(rec, plan_of, {c: True for c in plan_of})
    t = T0 + timedelta(days=10, hours=12)
    paths, n, _ = mc.donor_paths(pool, "p", t, None, 30, 200, np.random.default_rng(0), exclude="SELF")
    assert n == 2 and set(np.unique(paths[:, :, 0])) <= {100.0, 1000.0}  # other plan and the customer itself excluded
    assert mc.donor_paths(pool, "p", T0 + timedelta(days=1), None, 30, 5, np.random.default_rng(0), exclude="SELF") is None
    # nearest level wins when there are more donors than DONORS_K
    old_k = mc.DONORS_K
    mc.DONORS_K = 1
    try:
        paths, n, _ = mc.donor_paths(pool, "p", t, 4 * 120.0, 30, 50, np.random.default_rng(0), exclude="SELF")
    finally:
        mc.DONORS_K = old_k
    assert n == 1 and (paths[:, :, 0] == 100).all()

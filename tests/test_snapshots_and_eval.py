"""Snapshots must use only what had arrived by t; baselines and metrics on known cases."""
import numpy as np
import pandas as pd
import pytest

from takfi.evaluation.labels import attach_labels
from takfi.evaluation.metrics import score
from takfi.features.snapshot import build_snapshots
from takfi.generator.config import load_config
from takfi.generator.run import OBSERVED, generate
from takfi.models.baselines import alert_80, moving_average


@pytest.fixture(scope="module")
def tables():
    return generate(load_config(n_customers=40))


def observed(t):
    return {k: t[k].copy() for k in OBSERVED}


def _with_twin(obs: dict, cid: str, twin: str, cutoff: pd.Timestamp) -> dict:
    """A twin of cid: identical up to the cutoff, a different future after it."""
    out = {}
    for k, df in obs.items():
        if "customer_id" not in df.columns:
            out[k] = df
            continue
        copy = df[df.customer_id == cid].copy()
        copy["customer_id"] = twin
        if k == "usage_records":
            future = copy.record_available_at.isna() | (copy.record_available_at > cutoff)
            for col in ("general_used_mb", "social_used_mb"):  # usage jumps later
                copy[col] = copy[col].mask(future, copy[col] * 3)
            copy["general_balance_mb"] = copy["general_balance_mb"].mask(future, 0)
        out[k] = pd.concat([df, copy], ignore_index=True)
    return out


def test_twin_customers_get_identical_snapshots_until_their_histories_differ(tables):
    """The brief's leakage test: same history up to day 15, different afterwards."""
    obs = observed(tables)
    cid = "C00001"
    start = obs["billing_cycles"].query("customer_id == @cid").cycle_start.min()
    cutoff = start + pd.Timedelta(days=15)
    snaps = build_snapshots(_with_twin(obs, cid, "TWIN", cutoff))
    a = snaps[(snaps.customer_id == cid) & (snaps.t <= cutoff)].drop(columns="customer_id").reset_index(drop=True)
    b = snaps[(snaps.customer_id == "TWIN") & (snaps.t <= cutoff)].drop(columns="customer_id").reset_index(drop=True)
    assert len(a) > 40
    pd.testing.assert_frame_equal(a, b)
    later_a = snaps[(snaps.customer_id == cid) & (snaps.t > cutoff + pd.Timedelta(days=3))].general_avg_3d_mb
    later_b = snaps[(snaps.customer_id == "TWIN") & (snaps.t > cutoff + pd.Timedelta(days=3))].general_avg_3d_mb
    assert not np.allclose(later_a.fillna(0), later_b.fillna(0))  # the test can fail: futures do differ


def test_snapshots_do_not_read_truth(tables):
    snaps = build_snapshots(observed(tables))
    assert not {"scenario", "first_deficit_at", "general_demand_mb", "deficit_ahead"} & set(snaps.columns)


def test_balance_estimate_is_exact_when_every_record_arrives_on_time(tables):
    obs = observed(tables)
    rec = obs["usage_records"]
    rec["record_available_at"] = rec["period_end"]  # instant reporting, nothing lost
    for col, true in (("general_used_mb", "general_served_mb"), ("social_used_mb", "social_served_mb"),
                      ("general_balance_mb", "general_balance_mb"), ("social_balance_mb", "social_balance_mb")):
        rec[col] = tables["truth_periods"][true].astype("Int64").to_numpy()
    snaps = build_snapshots(obs)
    p = tables["truth_periods"][["customer_id", "period_end", "general_balance_mb"]]
    m = snaps.merge(p.rename(columns={"period_end": "t", "general_balance_mb": "prev_balance"}), on=["customer_id", "t"])
    g = tables["allowance_grants"].query("source == 'addon' and kind == 'general'")
    bought = g.groupby(["customer_id", "starts_at"]).initial_mb.sum().rename("bought").reset_index()
    expired = g[["customer_id", "expires_at"]].rename(columns={"expires_at": "t"}).assign(exp=True).drop_duplicates()
    m = m.merge(bought.rename(columns={"starts_at": "t"}), on=["customer_id", "t"], how="left")
    m = m.merge(expired, on=["customer_id", "t"], how="left")
    m = m[m.exp.isna()]  # an add-on expiring exactly at t is a known simplification
    expected = m.prev_balance + m.bought.fillna(0).astype(float)
    assert len(m) > 1000
    assert (m.general_balance_est_mb == expected).all()


def test_baselines_on_hand_made_snapshots():
    s = pd.DataFrame({
        "general_granted_mb": [1000.0, 1000.0, 1000.0], "general_balance_est_mb": [250.0, 150.0, 900.0],
        "social_granted_mb": [np.nan] * 3, "social_balance_est_mb": [np.nan] * 3, "social_unlimited": [True] * 3,
        "hours_left": [48.0, 48.0, 48.0],
        "general_avg_3d_mb": [10.0, 10.0, 200.0], "social_avg_3d_mb": [5.0, 5.0, 5.0]})
    assert alert_80(s).tolist() == [False, True, False]
    # 48 h = 8 periods: 80 MB needed vs 250 / 150 left; 1600 needed vs 900 left
    assert moving_average(s).tolist() == [False, False, True]


def test_metrics_count_one_alert_per_cycle_before_the_deficit():
    t = pd.to_datetime(["2027-01-01 00:00", "2027-01-01 06:00", "2027-01-02 12:00", "2027-01-03 00:00"])
    deficit = pd.Timestamp("2027-01-03 00:00")
    s = pd.DataFrame({"customer_id": ["A"] * 4 + ["B"] * 4, "cycle_index": 1, "t": list(t) * 2,
                      "event_at": [deficit] * 4 + [pd.NaT] * 4})
    s = s.assign(already_event=False)
    alert = pd.Series([False, True, True, False, False, False, True, False])
    r = score(s, alert)  # A alerted 42h ahead, B is a false alert
    assert (r["alerts"], r["event_cycles"]) == (2, 1)
    assert r["precision"] == 0.5 and r["recall_24h"] == 1.0 and r["median_lead_hours"] == 42


def test_labels(tables):
    obs = observed(tables)
    snaps = attach_labels(build_snapshots(obs), tables["truth_cycles"], obs["usage_records"])
    assert not (snaps.event_ahead & snaps.already_event).any()
    assert (snaps.hours_to_event.dropna() >= 0).all()
    assert snaps.event_at.equals(snaps.first_exhaustion_at)


def test_exhaustion_label_is_observable_and_matches_the_simulated_deficit(tables):
    """The target is built from observed records only, and agrees with the hidden deficit."""
    from takfi.evaluation.labels import exhaustion_events
    ex = exhaustion_events(observed(tables)["usage_records"])
    c = tables["truth_cycles"].merge(ex, on=["customer_id", "cycle_index"], how="left")
    both = c.first_deficit_at.notna() & c.first_exhaustion_at.notna()
    agree = (c.first_deficit_at.notna() == c.first_exhaustion_at.notna()).mean()
    assert agree > 0.95
    gap = (c.first_exhaustion_at - c.first_deficit_at)[both].abs().dt.total_seconds() / 3600
    assert (gap <= 6).mean() > 0.95


def test_deficit_target_still_available_for_analysis(tables):
    snaps = attach_labels(build_snapshots(observed(tables)), tables["truth_cycles"], target="deficit")
    assert snaps.event_at.equals(snaps.first_deficit_at)


def test_scores_reproduce_the_fixed_rules_and_curve_is_monotone(tables):
    from takfi.evaluation.metrics import pick_threshold, pr_curve
    from takfi.models.baselines import projection_score, usage_share_score
    obs = observed(tables)
    snaps = attach_labels(build_snapshots(obs), tables["truth_cycles"], obs["usage_records"])
    assert (alert_80(snaps) == (usage_share_score(snaps) >= 0.8)).all()
    assert (moving_average(snaps) == (projection_score(snaps) > 1)).all()
    curve = pr_curve(snaps, usage_share_score(snaps), [0.5, 0.7, 0.9])
    assert curve.alerts.is_monotonic_decreasing and curve.recall_any.is_monotonic_decreasing
    th = pick_threshold(curve, recall_24h=0.0)
    assert th in (0.5, 0.7, 0.9)


def test_bootstrap_interval_contains_the_point_estimate(tables):
    from takfi.evaluation.metrics import bootstrap
    obs = observed(tables)
    snaps = attach_labels(build_snapshots(obs), tables["truth_cycles"], obs["usage_records"])
    a = alert_80(snaps)
    point, ci = score(snaps, a), bootstrap(snaps, a, n=200)
    for k in ("precision", "recall_24h"):
        assert ci[k][0] <= point[k] <= ci[k][1]


def test_label_audit_counts_both_directions_and_censoring_uses_fit_data_only(tables):
    from takfi.evaluation.label_audit import agreement, censoring_bias
    from takfi.evaluation.splits import assign_groups
    a = agreement(tables)
    assert a["both"] + a["neither"] + a["deficit_without_exhaustion"] + a["exhaustion_without_deficit"] == a["cycles"]
    p = censoring_bias(tables)
    assert not p.customer_id.map(assign_groups(tables["subscriptions"])).eq("test").any()
    assert (p[~p.censored].served_left == p[~p.censored].demand_left).mean() > 0.95


def test_model_features_are_identical_for_twins_until_their_histories_differ(tables):
    """The leakage test again, on every model feature (history, CUSUM, previous cycle, calendar)."""
    from takfi.features.model_features import ALL_FEATURES, build_features
    obs = observed(tables)
    cid = "C00001"
    start = obs["billing_cycles"].query("customer_id == @cid").cycle_start.min()
    cutoff = start + pd.Timedelta(days=40)  # inside cycle 2: the previous-cycle features are exercised
    twin = _with_twin(obs, cid, "TWIN", cutoff)
    f = build_features(build_snapshots(twin), twin)
    a = f[(f.customer_id == cid) & (f.t <= cutoff)][ALL_FEATURES].reset_index(drop=True)
    b = f[(f.customer_id == "TWIN") & (f.t <= cutoff)][ALL_FEATURES].reset_index(drop=True)
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b)
    later = lambda c: f[(f.customer_id == c) & (f.t > cutoff + pd.Timedelta(days=2))].cusum_up_3d.fillna(0).to_numpy()
    assert not np.allclose(later(cid), later("TWIN"))


def _targets(rows, social_unlimited=False, fallback=True):
    from takfi.features.model_features import next_period_targets
    t = pd.date_range("2027-01-01", periods=len(rows), freq="6h")
    rec = pd.DataFrame(rows, columns=["general_used_mb", "social_used_mb", "general_balance_mb", "social_balance_mb"])
    rec = rec.astype("Float64").assign(customer_id="A", period_start=t)
    snaps = pd.DataFrame({"customer_id": "A", "t": t, "social_unlimited": social_unlimited})
    return next_period_targets(snaps, rec, pd.Series(fallback, index=snaps.index))


def test_next_period_target_keeps_true_zero_and_drops_missing_records():
    y = _targets([[0, 0, 500, 100], [None, None, None, None], [40, 10, 460, 90]])
    assert y.general_next_mb.tolist()[0] == 0 and y.general_next_ok.tolist() == [True, False, True]
    assert np.isnan(y.general_next_mb.iloc[1])


def test_next_period_target_is_censored_when_the_balance_ran_out():
    """Before exhaustion: kept (heavy usage too). The period that empties the balance and the ones
    after it: censored. After an add-on refill: kept again."""
    y = _targets([[900, 0, 100, 50], [100, 0, 0, 50], [0, 0, 0, 50], [300, 0, 1700, 50]])
    assert y.general_next_ok.tolist() == [True, False, False, True]


def test_social_target_with_fallback_is_uncensored_while_general_data_is_left():
    y = _targets([[0, 300, 800, 0], [0, 300, 0, 0]], fallback=True)
    assert y.social_next_ok.tolist() == [True, False]
    y = _targets([[0, 300, 800, 0]], fallback=False)
    assert y.social_next_ok.tolist() == [False]
    y = _targets([[0, 300, 800, None]], social_unlimited=True)
    assert y.social_next_ok.tolist() == [True]

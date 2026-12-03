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
            copy.loc[future, ["general_used_mb", "social_used_mb"]] *= 3  # usage jumps later
            copy.loc[future, ["general_balance_mb"]] = 0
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
                      "first_deficit_at": [deficit] * 4 + [pd.NaT] * 4})
    s = s.assign(already_deficit=False)
    alert = pd.Series([False, True, True, False, False, False, True, False])
    r = score(s, alert)  # A alerted 42h ahead, B is a false alert
    assert (r["alerts"], r["deficit_cycles"]) == (2, 1)
    assert r["precision"] == 0.5 and r["recall_24h"] == 1.0 and r["median_lead_hours"] == 42


def test_labels(tables):
    snaps = attach_labels(build_snapshots(observed(tables)), tables["truth_cycles"])
    assert not (snaps.deficit_ahead & snaps.already_deficit).any()
    assert (snaps.hours_to_deficit.dropna() >= 0).all()

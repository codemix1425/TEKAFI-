"""P1: late older records, label maturity at the cutoff, P1 features known at t, finer roles."""
import numpy as np
import pandas as pd
import pytest

from takfi.features.model_features import FEATURES_C, P1_FEATURES, build_features
from takfi.features.snapshot import build_snapshots
from takfi.generator.config import load_config
from takfi.generator.run import OBSERVED, generate
from takfi.models.dataset import label_maturity
from takfi.models.p1 import p1_roles, peak_mb

T0 = pd.Timestamp("2027-01-01")
H = pd.Timedelta(hours=6)
NAT = pd.NaT


def _obs(rec_rows, grant_rows, debit_rows):
    rec = pd.DataFrame(rec_rows, columns=["period_start", "record_available_at", "general_used_mb", "general_balance_mb"])
    rec = rec.assign(customer_id="C", cycle_index=1, social_used_mb=0.0, social_balance_mb=np.nan)
    cyc = pd.DataFrame({"customer_id": ["C"], "cycle_index": [1], "cycle_start": [T0],
                        "renewal_date": [T0 + pd.Timedelta(days=30)]})
    g = pd.DataFrame(grant_rows, columns=["grant_id", "source", "kind", "initial_mb", "starts_at", "expires_at"])
    g = g.assign(customer_id="C", cycle_index=1)
    d = pd.DataFrame(debit_rows, columns=["grant_id", "period_start", "mb", "record_available_at"]).assign(customer_id="C")
    return {"usage_records": rec, "billing_cycles": cyc, "allowance_grants": g, "allowance_debits": d}


def test_late_older_record_is_not_deducted_twice():
    # add-on first; P0 (10 MB from the add-on) arrives AFTER the newer P1
    grants = [("plan", "plan", "general", 100, T0, T0 + pd.Timedelta(days=30)),
              ("ad", "addon", "general", 50, T0, T0 + 2 * H)]
    rec = [(T0, T0 + 3 * H, 10.0, 140.0), (T0 + H, T0 + 2 * H, 10.0, 130.0), (T0 + 2 * H, T0 + 4 * H, 0.0, 100.0)]
    deb = [("ad", T0, 10, T0 + 3 * H), ("ad", T0 + H, 10, T0 + 2 * H)]
    s = build_snapshots(_obs(rec, grants, deb), {"C": False}).set_index("t")
    # at t = T0+12h: latest record P1 (130 = plan 100 + add-on 30); the add-on expired with 30 left
    assert s.loc[T0 + 2 * H, "general_balance_est_mb"] == 100  # before P1: 90 (P0's 10 MB counted twice)
    assert s.loc[T0 + 2 * H, "pending_before_latest"] == 1


def test_unseen_usage_is_charged_only_to_grants_valid_when_it_happened():
    # P0's record is lost; only the add-on existed then. The plan starts later and is drawn first.
    grants = [("ad", "addon", "general", 100, T0, T0 + 2 * H),
              ("plan", "plan", "general", 100, T0 + H, T0 + pd.Timedelta(days=30))]
    rec = [(T0, NAT, np.nan, np.nan), (T0 + H, T0 + H + pd.Timedelta(hours=1), 10.0, 160.0),
           (T0 + 2 * H, T0 + 4 * H, 0.0, 90.0)]
    deb = [("ad", T0, 30, NAT), ("plan", T0 + H, 10, T0 + H + pd.Timedelta(hours=1))]
    s = build_snapshots(_obs(rec, grants, deb), {"C": True}).set_index("t")
    assert s.loc[T0 + 2 * H, "general_balance_est_mb"] == 90  # charging the plan instead would give 60


def test_label_maturity_at_the_cutoff():
    cut = T0 + pd.Timedelta(days=10)
    e = T0 + pd.Timedelta(days=5)
    tab = pd.DataFrame({
        "customer_id": ["A", "B", "C", "D"], "cycle_index": 1, "t": T0 + H, "role": ["train", "train", "validation", "validation_late"],
        "event_at": [NAT, e, NAT, NAT], "event_known_at": [NAT, e + H, NAT, NAT],
        "general_next_mb": 1.0, "social_next_mb": 1.0, "general_next_ok": True, "social_next_ok": True})
    rows = []
    for c in "ABCD":
        for k in range(40):
            ps = T0 + k * H
            rows.append((c, 1, ps, ps + H, ps + pd.Timedelta(hours=8)))
    r = pd.DataFrame(rows, columns=["customer_id", "cycle_index", "period_start", "period_end", "record_available_at"])
    late = (r.period_start == cut - H) & r.customer_id.isin(["A", "B", "D"])  # still pending at the cutoff
    r.loc[late, "record_available_at"] = cut + pd.Timedelta(hours=30)
    r = r[~((r.customer_id == "C") & (r.period_start >= T0 + pd.Timedelta(days=9)))]  # C ended a day before
    lost = (r.customer_id == "C") & (r.period_start == T0 + 4 * H)  # missing for days: lost, not pending
    r.loc[lost, "record_available_at"] = NAT
    late_target = (r.customer_id == "A") & (r.period_start == T0 + H)
    r.loc[late_target, "record_available_at"] = cut + H
    out = label_maturity(tab, r, cut).set_index("customer_id")
    assert not out.loc["A", "label_mature"]  # no event known, a record still pending: not a negative
    assert out.loc["B", "label_mature"]  # event known by the cutoff, the pending record comes after it
    assert out.loc["C", "label_mature"]  # a long-missing record does not block the label
    assert out.loc["D", "label_mature"]  # validation_late: scored after the fact
    assert np.isnan(out.loc["A", "general_next_mb"]) and not out.loc["A", "general_next_ok"]
    assert out.loc["B", "general_next_mb"] == 1.0


@pytest.fixture(scope="module")
def tables():
    return generate(load_config(n_customers=40))


def test_p1_features_are_identical_for_twins_until_their_histories_differ(tables):
    """Twin with a different future: more usage AND an add-on bought after the cutoff."""
    obs = {k: tables[k].copy() for k in OBSERVED}
    cid = "C00001"
    start = obs["billing_cycles"].query("customer_id == @cid").cycle_start.min()
    cutoff = start + pd.Timedelta(days=40)
    out = {}
    for k, df in obs.items():
        if "customer_id" not in df.columns:
            out[k] = df
            continue
        tw = df[df.customer_id == cid].copy()
        tw["customer_id"] = "TWIN"
        if k == "usage_records":
            future = tw.record_available_at.isna() | (tw.record_available_at > cutoff)
            tw["general_used_mb"] = tw.general_used_mb.mask(future, tw.general_used_mb * 3)
        if k == "allowance_grants":
            extra = tw.iloc[[0]].copy()
            extra[["grant_id", "source", "kind", "initial_mb"]] = ["TWIN-future", "addon", "general", 5000]
            extra["starts_at"], extra["expires_at"] = cutoff + H, cutoff + pd.Timedelta(days=3)
            tw = pd.concat([tw, extra])
        out[k] = pd.concat([df, tw], ignore_index=True)
    f = build_features(build_snapshots(out), out)
    a = f[(f.customer_id == cid) & (f.t <= cutoff)][FEATURES_C].reset_index(drop=True)
    b = f[(f.customer_id == "TWIN") & (f.t <= cutoff)][FEATURES_C].reset_index(drop=True)
    assert len(a) > 100 and set(P1_FEATURES) <= set(f.columns)
    pd.testing.assert_frame_equal(a, b)
    after = f[(f.customer_id == "TWIN") & (f.t > cutoff + H)]
    assert after.hours_since_last_purchase.notna().any()  # the future purchase does show up later


def test_p1_feature_values_on_a_known_case():
    grants = [("plan", "plan", "general", 1000, T0, T0 + pd.Timedelta(days=30)),
              ("ag", "addon", "general", 300, T0 + H, T0 + pd.Timedelta(days=2)),
              ("as", "addon", "social", 200, T0 + H, T0 + pd.Timedelta(days=2))]  # one purchase, two grants
    rec = [(T0 + k * H, T0 + (k + 1) * H, 0.0, 1000.0 + (300 if k >= 1 else 0)) for k in range(4)]
    s = build_snapshots(_obs(rec, grants, []), {"C": True}).set_index("t")
    r = s.loc[T0 + 3 * H]
    assert r.addons_this_cycle == 1 and r.hours_since_last_purchase == 12
    assert r.hours_to_next_expiry == 48 - 18 and r.expiring_before_renewal_mb == 500
    assert r.general_plan_left_est_mb == 1000 and r.general_addon_left_est_mb == 300
    assert r.hours_since_latest_record == 0 and r.pending_in_cycle == 0


def test_p1_roles_stay_inside_the_saved_split():
    ids = [f"C{i:04d}" for i in range(400)]
    tab = pd.DataFrame({"customer_id": ids, "role": np.resize(["train", "validation", "calibration", "validation_late"], 400)})
    cfg = {"roles": {"early_stopping_share": 0.1, "confirm_share": 0.5}}
    r = p1_roles(tab, cfg)
    assert set(r[tab.role == "train"]) == {"train_fit", "train_es"}
    assert set(r[tab.role == "calibration"]) == {"cal_fit", "confirm"}
    assert (r[tab.role.isin(["validation", "validation_late"])] == tab.role[tab.role.isin(["validation", "validation_late"])]).all()
    assert (p1_roles(tab, cfg) == r).all()  # stable


def test_peak_memory_is_measured():
    assert peak_mb() > 10

"""Regression tests for the P0 bugs confirmed in the Codex review (one test per confirmed bug)."""
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from takfi import catalog
from takfi.catalog import Addon, Plan
from takfi.decision import montecarlo as mc
from takfi.decision.optimizer import daily_budget
from takfi.engine import Wallet
from takfi.evaluation import model_eval as me
from takfi.evaluation.forecast_eval import partial_choice
from takfi.evaluation.labels import attach_labels, exhaustion_events
from takfi.evaluation.metrics import summarize_cycles
from takfi.features.snapshot import build_snapshots
from takfi.generator.config import load_config
from takfi.generator.run import generate
from takfi.models import dataset

T0 = pd.Timestamp("2027-01-01")
H = pd.Timedelta(hours=6)
GB = 1024


# ---------- 1. snapshot balance: an add-on that expired between the latest record and t ----------

def _one_customer(rec_rows, grant_rows, debit_rows):
    rec = pd.DataFrame(rec_rows, columns=["period_start", "record_available_at", "general_used_mb",
                                          "general_balance_mb"])
    rec = rec.assign(customer_id="C", cycle_index=1, social_used_mb=0.0, social_balance_mb=np.nan)
    cyc = pd.DataFrame({"customer_id": ["C"], "cycle_index": [1], "cycle_start": [T0],
                        "renewal_date": [T0 + pd.Timedelta(days=30)]})
    grants = pd.DataFrame(grant_rows, columns=["grant_id", "source", "kind", "initial_mb", "starts_at", "expires_at"])
    grants = grants.assign(customer_id="C", cycle_index=1)
    debits = pd.DataFrame(debit_rows, columns=["grant_id", "period_start", "mb", "record_available_at"]).assign(customer_id="C")
    return {"usage_records": rec, "billing_cycles": cyc, "allowance_grants": grants, "allowance_debits": debits}


def test_snapshot_removes_what_was_left_in_an_add_on_that_expired_after_the_latest_record():
    # plan 100 MB + add-on 50 MB valid 12 h; 10 MB per period drawn from the add-on first
    grants = [("plan", "plan", "general", 100, T0, T0 + pd.Timedelta(days=30)),
              ("ad", "addon", "general", 50, T0, T0 + 2 * H)]
    rec = [(T0, T0 + H, 10.0, 140.0), (T0 + H, T0 + 2 * H, 10.0, 130.0),
           (T0 + 2 * H, T0 + 5 * H, 0.0, 100.0), (T0 + 3 * H, T0 + 4 * H, 0.0, 100.0)]
    deb = [("ad", T0, 10, T0 + H), ("ad", T0 + H, 10, T0 + 2 * H)]
    s = build_snapshots(_one_customer(rec, grants, deb)).set_index("t")
    # at t = T0+18h the latest arrived record is T0+6h (balance 130, of which 30 in the expired add-on)
    assert s.loc[T0 + 3 * H, "general_balance_est_mb"] == 100  # the old estimate was 130
    assert s.loc[T0 + 2 * H, "general_balance_est_mb"] == 100  # expired exactly at t
    assert s.loc[T0 + H, "general_balance_est_mb"] == 140  # still valid: unchanged


def test_snapshot_estimate_unchanged_when_nothing_expired():
    grants = [("plan", "plan", "general", 100, T0, T0 + pd.Timedelta(days=30))]
    rec = [(T0 + k * H, T0 + (k + 1) * H, 10.0, 90.0 - 10 * k) for k in range(4)]
    deb = [("plan", T0 + k * H, 10, T0 + (k + 1) * H) for k in range(4)]
    s = build_snapshots(_one_customer(rec, grants, deb))
    assert (s.general_balance_est_mb.to_numpy() == [90, 80, 70]).all()


# ---------- 2-3. Monte Carlo: grants valid during pending periods; pending demand by time of day ----------

def _plan(general_gb=1, social_gb=1, fallback=True, plan_first=True):
    return Plan(plan_id="p", name="p", general_gb=general_gb, social_gb=social_gb, price_halala=100, source_id="t",
                cycle_days=30, social_fallback_to_general=fallback, plan_before_addons=plan_first)


def _grants(rows):
    return pd.DataFrame(rows, columns=["grant_id", "source", "kind", "initial_mb", "starts_at", "expires_at"])


NO_DEBITS = pd.DataFrame(columns=["grant_id", "period_start", "mb", "record_available_at"])


def test_add_on_that_served_a_pending_period_but_expired_before_t_is_kept():
    g = _grants([("plan", "plan", "general", 500, T0, T0 + pd.Timedelta(days=30)),
                 ("ad", "addon", "general", 500, T0, T0 + 2 * H)])
    p = _plan(plan_first=False)  # nearest expiry (the add-on) first
    t, pending = T0 + 3 * H, T0 + H
    times = [pending.to_pydatetime()] + [(t + k * H).to_pydatetime() for k in range(4)]
    paths = np.array([[[400, 0]] + [[125, 0]] * 4])
    w = mc.wallet_at(p, g, NO_DEBITS, t, since=pending)
    _, deficit = mc.run_paths(w, times, paths, t)
    assert deficit[0] == 0  # the pending 400 MB came from the add-on
    old = mc.wallet_at(p, g, NO_DEBITS, t)  # before the fix: add-on dropped, pending drawn from the plan
    _, deficit = mc.run_paths(old, times, paths, t)
    assert deficit[0] == 400


def test_non_contiguous_pending_periods_are_drawn_at_their_own_time_of_day():
    days = np.zeros((28, 4, 2))
    days[:, :, 0] = [10, 20, 30, 40]  # slot j of a history day = time of day of t + j*6h
    t = T0 + pd.Timedelta(days=10)
    pending = [t - 3 * H, t - 1 * H]  # gap between them
    ctx = mc.Context(_plan(), Wallet(), days, np.ones(28, bool), pending, [], None)
    out = mc._pending_own(ctx, np.ones(28), 5, np.random.default_rng(0), t)
    assert (out[:, 0, 0] == 20).all() and (out[:, 1, 0] == 40).all()


# ---------- 4. a plan with no social quota: an empty social balance is not an event ----------

def test_zero_social_is_not_an_event_on_a_plan_without_social_quota():
    rec = pd.DataFrame({"customer_id": ["A", "B"], "cycle_index": [1, 1], "period_start": [T0, T0],
                        "record_available_at": [T0 + H, T0 + H], "general_balance_mb": [500.0, 500.0],
                        "social_balance_mb": [0.0, 0.0]})
    g = pd.DataFrame({"customer_id": ["A", "B"], "cycle_index": [1, 1], "kind": ["general", "social"],
                      "initial_mb": [GB, GB]})  # A: no social grant at all; B: had a social quota
    ev = exhaustion_events(rec, social_counts=True, grants=g)
    assert list(ev.customer_id) == ["B"]
    with pytest.raises(ValueError):
        exhaustion_events(rec, social_counts=True)
    g = _grants([("plan", "plan", "general", GB, T0, T0 + pd.Timedelta(days=30))])
    w = mc.wallet_at(_plan(1, 0, fallback=False), g, NO_DEBITS, T0)
    assert not mc.counts_social(w)
    times = [(T0 + k * H).to_pydatetime() for k in range(4)]
    exhaust, _ = mc.run_paths(w, times, np.array([[[10, 0]] * 4]), T0)
    assert np.isinf(exhaust[0])


def test_label_eligibility_uses_only_what_was_known_at_t():
    rec = pd.DataFrame({"customer_id": ["A"] * 3, "cycle_index": [1] * 3, "period_start": [T0, T0 + H, T0 + 2 * H],
                        "record_available_at": [T0 + H, T0 + 4 * H, T0 + 3 * H],
                        "general_balance_mb": [10.0, 0.0, 0.0], "social_balance_mb": [np.nan] * 3})
    snaps = pd.DataFrame({"customer_id": "A", "cycle_index": 1, "t": [T0 + 2 * H, T0 + 4 * H]})
    tc = pd.DataFrame({"customer_id": ["A"], "cycle_index": [1], "first_deficit_at": [pd.NaT]})
    lab = attach_labels(snaps, tc, rec).set_index("t")
    # the event (T0+6h) has happened by both t, but its record arrives only at T0+24h
    assert lab.loc[T0 + 2 * H, "already_event"] and lab.loc[T0 + 2 * H, "eligible_at_t"]
    assert not lab.loc[T0 + 4 * H, "eligible_at_t"]


# ---------- 5. behavioral counterfactual: demand reacts to the balance ----------

@pytest.fixture(scope="module")
def small_run():
    return generate(load_config(n_customers=40))


def test_behavioral_replay_reproduces_the_simulated_history(small_run):
    t = small_run
    cats = catalog.load_all()
    prof = t["truth_profiles"].set_index("customer_id")
    checked = 0
    for c in prof.index[:8]:
        p = prof.loc[c]
        plan = cats[p.operator].plans[p.plan_id]
        cyc = t["billing_cycles"].query("customer_id == @c and cycle_index == 2").iloc[0]
        gr = t["allowance_grants"].query("customer_id == @c")
        de = t["allowance_debits"].query("customer_id == @c")
        tp = t["truth_periods"].query("customer_id == @c")
        ap = t["addon_purchases"]
        buys = ap[(ap.customer_id == c) & (ap.cycle_index == 2)] if len(ap.columns) else ap
        sched = tuple((b.purchased_at, cats[p.operator].addons[b.addon_id]) for b in buys.itertuples())
        start, ren = pd.Timestamp(cyc.cycle_start), pd.Timestamp(cyc.renewal_date)
        r = mc.behavioral_replay(plan, p, gr, de, tp, start, ren, scheduled=sched)
        hist = tp[(tp.period_start >= start) & (tp.period_start < ren)].sort_values("period_start")
        got = np.array([g + s for _, g, s in r["forecast"]])
        want = (hist.general_demand_mb + hist.social_demand_mb).to_numpy()
        assert len(got) == len(want) and np.abs(got - want).max() <= 3  # stored intent is rounded to 1 MB
        checked += 1
    assert checked == 8


def test_a_purchase_raises_demand_when_the_customer_rations():
    p = _plan(1, 0)
    cat = catalog.load_all()
    ad = Addon(addon_id="a", name="a", general_gb=5, social_gb=0, price_halala=500, source_id="t",
               validity_days=30, includes_minutes=False, operator=p.operator)
    g = _grants([("plan", "plan", "general", GB, T0, T0 + pd.Timedelta(days=30))])
    tp = pd.DataFrame({"period_start": pd.date_range(T0, periods=40, freq="6h"),
                       "general_intent_mb": 100, "social_intent_mb": 0})
    prof = {"level_general_mb": 400.0, "level_social_mb": 0.0, "rationing": 0.8}
    ren = T0 + pd.Timedelta(days=10)
    none = mc.behavioral_replay(p, prof, g, NO_DEBITS, tp, T0, ren)
    bought = mc.behavioral_replay(p, prof, g, NO_DEBITS, tp, T0, ren, (ad,))
    assert none["rationed_mb"] > 0 and bought["demand_mb"] > none["demand_mb"]
    no_rationing = mc.behavioral_replay(p, {**prof, "rationing": 0.0}, g, NO_DEBITS, tp, T0, ren)
    assert no_rationing["demand_mb"] == 40 * 100  # without rationing demand = intent
    assert cat  # catalog loads with default rules


# ---------- 6. test isolation ----------

def test_dev_run_loader_never_returns_a_test_customer(tmp_path, monkeypatch):
    run = tmp_path / "r"
    (run / "observed").mkdir(parents=True)
    (run / "truth").mkdir()
    pd.DataFrame({"group": ["train", "test", "validation"]}, index=pd.Index(["A", "B", "C"], name="customer_id")).to_csv(run / "split_manifest.csv")
    pd.DataFrame({"customer_id": ["A", "B", "C"], "x": [1, 2, 3]}).to_parquet(run / "observed" / "usage_records.parquet")
    pd.DataFrame({"customer_id": ["B", "C"], "y": [1, 2]}).to_parquet(run / "truth" / "periods.parquet")
    pd.DataFrame({"k": [1]}).to_parquet(run / "observed" / "meta.parquet")
    monkeypatch.setattr(dataset, "OUTPUT_DIR", tmp_path)
    t = dataset.load_dev_run("r")
    assert set(t["usage_records"].customer_id) == {"A", "C"} and set(t["truth_periods"].customer_id) == {"C"}
    assert len(t["meta"]) == 1


def test_development_table_loader_refuses_test_rows(tmp_path, monkeypatch):
    run = tmp_path / "r"
    run.mkdir()
    pd.DataFrame({"group": ["train", "test"]}, index=pd.Index(["A", "B"], name="customer_id")).to_csv(run / "split_manifest.csv")
    monkeypatch.setattr(dataset, "OUTPUT_DIR", tmp_path)
    pd.DataFrame({"customer_id": ["A", "B"], "role": ["train", "unused"]}).to_parquet(run / dataset.DEV_FILE)
    with pytest.raises(AssertionError):
        dataset.load_table("r")
    with pytest.raises(PermissionError):
        dataset.load_test_table("r")


# ---------- 7. freeze integrity ----------

@pytest.fixture
def frozen_run(tmp_path, monkeypatch):
    model = tmp_path / "r" / "model"
    model.mkdir(parents=True)
    (tmp_path / "r" / "test_manifest.json").write_text(json.dumps({"sha256": "abc"}))
    hashes = {k: "h" for k in me.REQUIRED} | {"model/classifier.txt": "h"}
    th = {("model", "false_alert_rate", 0.1): 0.91}
    frozen = {"run": "r", "test_sha256": "abc", "hashes": hashes, "settings": {"s": 1},
              "thresholds": [{"method": "model", "match": "false_alert_rate", "target": 0.1, "threshold": 0.91}]}
    (model / "frozen.json").write_text(json.dumps(frozen))
    state = {"hashes": dict(hashes), "chosen": dict(th)}
    monkeypatch.setattr(me, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(me, "_hashes", lambda name: state["hashes"])
    monkeypatch.setattr(me, "load_settings", lambda: {"s": 1})
    monkeypatch.setattr(me, "_dev", lambda name: (None, None))
    monkeypatch.setattr(me, "matched", lambda *a, **k: (None, state["chosen"]))
    return tmp_path, model, state


def test_check_frozen_passes_when_nothing_changed(frozen_run):
    assert me.check_frozen("r")["test_sha256"] == "abc"


def test_check_frozen_refuses_a_changed_file(frozen_run):
    _, _, state = frozen_run
    state["hashes"]["model/classifier.txt"] = "tampered"
    with pytest.raises(SystemExit, match="changed after freezing"):
        me.check_frozen("r")


def test_check_frozen_refuses_a_changed_test_file_or_threshold(frozen_run):
    root, _, state = frozen_run
    state["chosen"][("model", "false_alert_rate", 0.1)] = 0.5
    with pytest.raises(SystemExit, match="threshold changed"):
        me.check_frozen("r")
    (root / "r" / "test_manifest.json").write_text(json.dumps({"sha256": "other"}))
    with pytest.raises(SystemExit, match="test_manifest"):
        me.check_frozen("r")


def test_check_frozen_refuses_missing_required_files_and_a_second_final(frozen_run):
    _, model, _ = frozen_run
    f = json.loads((model / "frozen.json").read_text())
    (model / "final_lock.json").write_text("{}")
    with pytest.raises(SystemExit, match="already run"):
        me.check_frozen("r")
    (model / "final_lock.json").unlink()
    del f["hashes"]["model/predictions_dev.parquet"]
    (model / "frozen.json").write_text(json.dumps(f))
    with pytest.raises(SystemExit, match="required files missing"):
        me.check_frozen("r")


def test_final_uses_the_frozen_thresholds_without_reselecting(monkeypatch):
    sel = pd.DataFrame({"x": [1.0]})
    monkeypatch.setattr(me, "_risks", lambda df: {"model": (pd.Series([0.95]), [0.5, 0.9])})
    monkeypatch.setattr(me, "pr_curve", lambda *a: (_ for _ in ()).throw(AssertionError("re-selected")))
    monkeypatch.setattr(me, "score", lambda ev, alert: {"alerted": bool(alert.iloc[0])})
    monkeypatch.setattr(me, "bootstrap", lambda ev, alert: {})
    settings = {"match_recall_24h": [], "match_false_alert_rate": [0.1]}
    rows, chosen = me.matched(sel, sel, settings, {("model", "false_alert_rate", 0.1): 0.91})
    assert chosen == {("model", "false_alert_rate", 0.1): 0.91} and rows.alerted.iloc[0]


# ---------- 8. metrics: denominators and F1 by hand ----------

def test_cycle_metrics_by_hand():
    e = T0 + pd.Timedelta(days=5)
    c = pd.DataFrame({  # 4 event cycles, 2 without; 3 alerts on event cycles (lead 48, 30, 10 h) + 1 false
        "event_at": [e, e, e, e, pd.NaT, pd.NaT],
        "first_alert_at": [e - pd.Timedelta(hours=48), e - pd.Timedelta(hours=30), e - pd.Timedelta(hours=10), pd.NaT, T0, pd.NaT],
        "lead_hours": [48, 30, 10, np.nan, np.nan, np.nan]})
    m = summarize_cycles(c)
    assert (m["cycles"], m["event_cycles"], m["alerts"]) == (6, 4, 4)
    assert m["precision"] == 3 / 4 and m["false_alert_rate"] == 1 / 4 and m["fpr"] == 1 / 2
    assert m["recall_any"] == 3 / 4 and m["recall_24h"] == 2 / 4 and m["precision_24h"] == 2 / 4
    assert np.isclose(m["f1_any"], 0.75) and np.isclose(m["f1_24h"], 0.5)  # F1 of matching pairs only


# ---------- 9. decision: daily budget with an expiring add-on; partial ranking ----------

def test_daily_budget_counts_an_add_on_only_while_it_is_valid():
    p = Plan(operator="zain", plan_id="p", name="p", general_gb=1, social_gb=0, price_halala=100, source_id="t",
             cycle_days=10, social_fallback_to_general=True)
    ad = Addon(operator="zain", addon_id="a", name="a", general_gb=4, social_gb=0, price_halala=100, source_id="t",
               validity_days=1, includes_minutes=False)
    w = Wallet()
    t = datetime(2026, 1, 1)
    renewal = w.start_cycle(p, t)
    w.add_addon(ad, t)
    b = daily_budget(w, t, renewal)
    assert b.general_mb_per_day < 5 * GB / 10 / 2  # the naive (1 + 4 GB) / 10 days = 512 MB/day
    per = b.general_mb_per_day // 4
    for budget, short in ((per, False), (per + 1, True)):
        x = Wallet()
        x.start_cycle(p, t)
        x.add_addon(ad, t)
        deficit = sum(x.consume(t + timedelta(hours=6 * k), budget, 0).deficit_mb for k in range(40))
        assert (deficit > 0) == short


def test_partial_recommendation_minimises_the_remaining_shortage_before_price():
    a, b, c = ("cheap",), ("mid",), ("dear",)
    cost = {a: 100, b: 300, c: 900}.get
    p_cover = {a: 0.1, b: 0.4, c: 0.4}
    exp_def = {a: 3000.0, b: 500.0, c: 500.0}
    assert partial_choice(p_cover, exp_def, lambda x: cost(x)) == b  # not the cheapest, and the tie goes to price


def test_groups_are_never_recomputed_on_a_subset():
    """assign_groups depends on the whole population: dev paths must read the saved split."""
    from takfi.evaluation.splits import assign_groups
    subs = pd.DataFrame({"customer_id": [f"C{i:03d}" for i in range(200)], "plan_id": ["p"] * 200})
    full = assign_groups(subs)
    dev = assign_groups(subs[full.reindex(subs.customer_id).ne("test").to_numpy()])
    assert (dev != full.reindex(dev.index)).any()  # recomputing on a subset moves customers


def test_split_groups_reads_the_saved_manifest(tmp_path, monkeypatch):
    run = tmp_path / "r"
    run.mkdir()
    pd.DataFrame({"group": ["train", "test"]}, index=pd.Index(["A", "B"], name="customer_id")).to_csv(run / "split_manifest.csv")
    (run / "split_manifest.json").write_text(json.dumps({"cutoff": "2027-03-01 00:00:00", "test_cycle": 3}))
    monkeypatch.setattr(dataset, "OUTPUT_DIR", tmp_path)
    g, cut = dataset.split_groups("r")
    assert g.to_dict() == {"A": "train", "B": "test"} and cut == pd.Timestamp("2027-03-01")

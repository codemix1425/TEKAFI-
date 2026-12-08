"""One table per run: snapshot features (observed), labels and targets, and the split role.

Roles (splits.py + one analysis-only role):
- train / validation / calibration: fit-period cycles of those customers
- test: last cycle of test customers. FROZEN: stored in its own file, readable only through
  load_test_table(), which model_eval --final calls after the freeze check.
- validation_late: last cycle of VALIDATION customers (inside the test period). Used only to
  measure the shift over time with the same customers; never for choosing anything.
Files in data/generated/<run>/: model_table_dev.parquet, model_table_test.parquet,
split_manifest.csv (customer -> group), split_manifest.json (cutoff date) and test_manifest.json
(sha256 of the test file, written when it is built, checked before it may be opened).
Isolation: the development file holds ONLY the roles in DEV_ROLES and never a row of a test
customer (their earlier cycles included); raw run tables for development are read through
load_dev_run(), which filters the test customers out while reading.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from takfi import catalog
from takfi.evaluation.labels import attach_labels
from takfi.evaluation.splits import TEST_CYCLE, assign_groups, cutoff, split
from takfi.features.model_features import build_features, next_period_targets
from takfi.features.snapshot import build_snapshots
from takfi.generator.run import OBSERVED, OUTPUT_DIR
from takfi.validation.report import load_run

DEV_FILE, TEST_FILE = "model_table_dev.parquet", "model_table_test.parquet"
DEV_ROLES = ("train", "validation", "calibration", "validation_late")


def _plan_fallback(table: pd.DataFrame, t: dict, fallback_override: bool | None) -> pd.Series:
    cats = catalog.load_all()
    subs = t["subscriptions"].merge(t["customers"], on="customer_id")
    fb = {r.customer_id: cats[r.operator].plans[r.plan_id].social_fallback_to_general for r in subs.itertuples()}
    out = table.customer_id.map(fb).astype(bool)
    return out if fallback_override is None else pd.Series(fallback_override, index=table.index)


def _true_next(truth_periods: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Simulation only: true demand of the next 6 hours (diagnostics of censoring)."""
    p = truth_periods[["customer_id", "period_start", "general_demand_mb", "social_demand_mb"]].rename(
        columns={"period_start": "t", "general_demand_mb": "general_true_next_mb", "social_demand_mb": "social_true_next_mb"})
    m = snaps[["customer_id", "t"]].merge(p, on=["customer_id", "t"], how="left", validate="one_to_one")
    return m[["general_true_next_mb", "social_true_next_mb"]].astype("float64").set_index(snaps.index)


def table_from(t: dict[str, pd.DataFrame], fallback: bool = True, groups: pd.Series | None = None,
               cut: pd.Timestamp | None = None, plan_first: dict | None = None) -> pd.DataFrame:
    """fallback: the run's social_fallback_to_general setting (False only in the sensitivity run).
    groups / cut: the SAVED split, required when t holds only part of the customers (dev run).
    plan_first: customer -> plan_before_addons (public rule, used to rebuild expired balances)."""
    obs = {k: t[k] for k in OBSERVED}
    snaps = build_snapshots(obs, plan_first)
    feats = build_features(snaps, obs)
    feats = attach_labels(feats, t["truth_cycles"], t["usage_records"], social_counts=not fallback,
                          grants=t["allowance_grants"])
    feats["social_fallback"] = _plan_fallback(feats, t, None if fallback else False)
    feats = pd.concat([feats, next_period_targets(feats, t["usage_records"], feats.social_fallback),
                       _true_next(t["truth_periods"], feats)], axis=1)

    if groups is None:
        groups = assign_groups(t["subscriptions"])
    feats["role"] = "unused"
    for role, part in split(feats, groups, t["billing_cycles"], cut).items():
        feats.loc[part.index, "role"] = role
    late = feats.customer_id.map(groups).eq("validation") & (feats.cycle_index == TEST_CYCLE)
    feats.loc[late, "role"] = "validation_late"
    prof = t["truth_profiles"][["customer_id", "scenario", "cv", "noise_family", "tenure_days_at_start"]]
    feats = feats.merge(prof.rename(columns={"tenure_days_at_start": "tenure_at_start"}), on="customer_id", how="left")
    feats.attrs["groups"] = groups
    feats.attrs["cutoff"] = cutoff(t["billing_cycles"], groups) if cut is None else cut
    return feats


MATURITY_WAIT_H = 72  # longest observed record delay is 57 h: a record still missing 72 h after its
                      # period ended is treated as lost; a younger missing one may still arrive


def label_maturity(table: pd.DataFrame, usage_records: pd.DataFrame, cut: pd.Timestamp,
                   fit_roles=("train", "validation", "calibration")) -> pd.DataFrame:
    """Labels as they could be known at the cutoff, for the roles used to fit or choose anything.
    A cycle's label is mature when no record of it is still pending at the cutoff (not arrived and
    younger than MATURITY_WAIT_H), or when the event was already known by the cutoff with no pending
    record before it. Immature cycles are NOT negatives: label_mature=False and they are left out
    of fitting and selection. The next-6-hour target of a period whose record arrived after the
    cutoff is unknown there (NaN). validation_late is scored after the fact: always mature."""
    out = table.copy()
    fit = out.role.isin(fit_roles).to_numpy()
    r = usage_records[["customer_id", "cycle_index", "period_start", "period_end", "record_available_at"]]
    wait = pd.Timedelta(hours=MATURITY_WAIT_H)
    pending = r[~(r.record_available_at <= cut).fillna(False) & (r.period_end > cut - wait) & (r.period_start < cut)]
    first_pending = pending.groupby(["customer_id", "cycle_index"]).period_start.min().rename("first_pending_at")
    out = out.merge(first_pending, on=["customer_id", "cycle_index"], how="left")
    known = out.event_known_at.notna() & (out.event_known_at <= cut)
    before = out.first_pending_at.notna() & (out.event_at.isna() | (out.first_pending_at < out.event_at))
    out["label_mature"] = ~fit | out.first_pending_at.isna() | (known & ~before)
    rec = r.rename(columns={"period_start": "t"})[["customer_id", "t", "record_available_at"]]
    arrival = out[["customer_id", "t"]].merge(rec, on=["customer_id", "t"], how="left").record_available_at.to_numpy()
    late_target = fit & ~(pd.Series(arrival) <= cut).fillna(False).to_numpy()
    for kind in ("general", "social"):
        out.loc[late_target, f"{kind}_next_mb"] = np.nan
        out.loc[late_target, f"{kind}_next_ok"] = False
    return out.drop(columns="first_pending_at")


def build_table(name: str) -> None:
    manifest = json.loads((OUTPUT_DIR / name / "manifest.json").read_text(encoding="utf-8"))
    fallback = (manifest.get("rule_overrides") or {}).get("social_fallback_to_general", True)
    table = table_from(load_run(name), fallback)
    out = OUTPUT_DIR / name
    groups, cut = table.attrs["groups"], table.attrs["cutoff"]
    table.attrs = {}
    test_ids = groups.index[groups == "test"]
    table[table.role.isin(DEV_ROLES) & ~table.customer_id.isin(test_ids)].to_parquet(out / DEV_FILE, index=False)
    table[table.role == "test"].to_parquet(out / TEST_FILE, index=False)
    (out / "test_manifest.json").write_text(json.dumps({"file": TEST_FILE, "sha256": sha256_file(out / TEST_FILE),
                                                        "customers": int(len(test_ids))}, indent=2))
    groups.rename("group").to_frame().sort_index().to_csv(out / "split_manifest.csv")
    (out / "split_manifest.json").write_text(json.dumps({"cutoff": str(cut), "test_cycle": TEST_CYCLE}, indent=2))


def load_table(name: str, rebuild: bool = False) -> pd.DataFrame:
    """Development table: every role EXCEPT test."""
    path = OUTPUT_DIR / name / DEV_FILE
    if rebuild or not path.exists():
        build_table(name)
    table = pd.read_parquet(path)
    assert table.role.isin(DEV_ROLES).all(), "development table holds a role outside DEV_ROLES"
    assert not table.customer_id.isin(test_customer_ids(name)).any(), "development table holds a test customer"
    return table


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:  # bytes only: the content is never parsed
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_customer_ids(name: str) -> set[str]:
    g = pd.read_csv(OUTPUT_DIR / name / "split_manifest.csv", index_col=0).group
    return set(g.index[g == "test"])


def split_groups(name: str) -> tuple[pd.Series, pd.Timestamp]:
    """The run's saved split (customer -> group) and cutoff. Never recompute the groups on a subset:
    assign_groups places a customer by its position inside its plan, so it depends on everyone."""
    g = pd.read_csv(OUTPUT_DIR / name / "split_manifest.csv", index_col=0).group
    cut = pd.Timestamp(json.loads((OUTPUT_DIR / name / "split_manifest.json").read_text())["cutoff"])
    return g, cut


def run_rule_overrides(name: str) -> dict:
    """The plan-rule overrides the run was generated with (empty for the default rules)."""
    manifest = json.loads((OUTPUT_DIR / name / "manifest.json").read_text(encoding="utf-8"))
    return manifest.get("rule_overrides") or {}


def run_catalogs(name: str) -> dict:
    """Catalogs with the SAME rules the run was generated with: every part that replays the engine
    (Monte Carlo, truth replays, oracle) must use these, never the default catalog."""
    return catalog.load_all(rule_overrides=run_rule_overrides(name) or None)


def load_dev_run(name: str) -> dict[str, pd.DataFrame]:
    """The run's raw tables (observed + truth) WITHOUT the test customers: filtered while reading,
    so their rows never enter memory. Use this, not load_run, in every development path."""
    import pyarrow.parquet as pq
    excl = sorted(test_customer_ids(name))
    root, tables = OUTPUT_DIR / name, {}
    for sub, prefix in (("observed", ""), ("truth", "truth_")):
        for path in sorted((root / sub).glob("*.parquet")):
            has_id = "customer_id" in pq.read_schema(path).names
            df = pd.read_parquet(path, filters=[("customer_id", "not in", excl)] if has_id and excl else None)
            assert not has_id or not df.customer_id.isin(excl).any()
            tables[prefix + path.stem] = df
    return tables


def load_test_table(name: str, frozen: dict | None = None) -> pd.DataFrame:
    """Only for model_eval --final, with the record returned by check_frozen. Re-checks that the
    test file is byte-identical to the one fixed when it was built."""
    if not frozen or frozen.get("run") != name or "test_sha256" not in frozen:
        raise PermissionError("the test set opens only through model_eval --final after check_frozen")
    path = OUTPUT_DIR / name / TEST_FILE
    if sha256_file(path) != frozen["test_sha256"]:
        raise PermissionError("test file differs from the one fixed at build time")
    return pd.read_parquet(path)


def rows(table: pd.DataFrame, role: str) -> pd.DataFrame:
    """Snapshots of a role where the question still makes sense (the event has not happened yet)."""
    if role == "test":
        raise PermissionError("the test set is frozen: use takfi.evaluation.model_eval --final")
    return table[(table.role == role) & ~table.already_event]


def frozen_test_rows(test_table: pd.DataFrame) -> pd.DataFrame:
    return test_table[~test_table.already_event]

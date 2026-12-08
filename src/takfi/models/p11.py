"""P1.1: fix of the label-maturity selection bias found by the one-time test run of D.

    uv run python -m takfi.models.p11 --name n10000 --step train    # version E (development data only)
    uv run python -m takfi.models.p11 --name n10000 --step check    # validation + validation_late, by cycle
    uv run python -m takfi.models.p11 --name n10000 --step test     # POST-HOC test score (test already opened)

The bug (P1, dataset.label_maturity): a cycle with a record still pending at the cutoff was kept
when its event was already known, and dropped otherwise. The kept 2nd-cycle training rows were
therefore ALL events (4,498 rows, 49 customers): the classifier learned "has a previous cycle =>
runs out", invisible on validation (97% first-cycle rows) and fatal on the 3rd cycle (test).
Fix: maturity no longer depends on the outcome: a cycle is mature only when no record of it is
pending at the cutoff (mature_v2). Then no 2nd-cycle row is left to learn from, so the three
previous-cycle features (prev_used_share_general, prev_exhausted, cycles_seen) cannot be learned
without bias from cycles 1-2: version E drops them. Everything else as B/D (settings, rows, seed);
quantile models: D's, unchanged. Threshold: validation, false alerts <= 10% (same rule as D).
The test result of E is POST-HOC: the test set was opened for D first, so it is not a clean holdout.
"""
import argparse
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from takfi.features.model_features import ALL_FEATURES
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import MATURITY_WAIT_H, split_groups, test_customer_ids
from takfi.models.p1 import FEATURES_D_QUANTILE, _fit, load_p1, load_p1_table, p1_dir, predict_version
from takfi.models.train import KINDS, PROB_GRID, _sample, load_settings

PREV_CYCLE = ["prev_used_share_general", "prev_exhausted", "cycles_seen"]
FEATURES_E = [f for f in ALL_FEATURES if f not in PREV_CYCLE]
FIT_ROLES = ("train", "validation", "calibration")


def mature_v2(name: str, table: pd.DataFrame) -> pd.Series:
    """True when no record of the snapshot's cycle is pending at the cutoff (fit roles); other roles
    are scored after the fact (always True). Independent of the outcome."""
    _, cut = split_groups(name)
    r = pd.read_parquet(OUTPUT_DIR / name / "observed" / "usage_records.parquet",
                        columns=["customer_id", "cycle_index", "period_start", "period_end", "record_available_at"],
                        filters=[("customer_id", "not in", sorted(test_customer_ids(name)))])
    wait = pd.Timedelta(hours=MATURITY_WAIT_H)
    pending = r[~(r.record_available_at <= cut).fillna(False) & (r.period_end > cut - wait) & (r.period_start < cut)]
    keys = pd.MultiIndex.from_frame(pending[["customer_id", "cycle_index"]].drop_duplicates())
    has = pd.MultiIndex.from_frame(table[["customer_id", "cycle_index"]]).isin(keys)
    return pd.Series(~has | ~table.role.isin(FIT_ROLES).to_numpy(), index=table.index)


def _rows(table: pd.DataFrame, role: str) -> pd.DataFrame:
    return table[(table.p1_role == role) & table.mature_v2 & table.eligible_at_t]


def train(name: str) -> dict:
    settings, seed = load_settings(), load_settings()["seed"]
    out = p1_dir(name) / "E"
    out.mkdir(exist_ok=True)
    t0 = time.time()
    table = load_p1_table(name)
    table["mature_v2"] = mature_v2(name, table)
    table["y"] = table.target_at_t.astype(int)
    tr, es, cal = _rows(table, "train_fit"), _rows(table, "train_es"), _rows(table, "cal_fit")
    c = settings["classifier"]
    tr_s = _sample(tr, c["max_train_rows"], seed)
    clf = _fit(tr_s, es, FEATURES_E, "y", c["params"], c["num_boost_round"], c["early_stopping"], seed)
    clf.save_model(str(out / "classifier.txt"))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(clf.predict(cal[FEATURES_E]), cal.y)
    (out / "calibration.json").write_text(json.dumps({"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}))
    for k in KINDS:
        for a in (0.1, 0.5, 0.9):
            shutil.copyfile(p1_dir(name) / "D" / f"quantile_{k}_{a}.txt", out / f"quantile_{k}_{a}.txt")
    preds = predict_version(table, out, FEATURES_E, FEATURES_D_QUANTILE)
    preds.to_parquet(out / "predictions_dev.parquet", index=False)
    table[["customer_id", "t", "mature_v2"]].to_parquet(out / "mature_v2.parquet", index=False)
    log = {"version": "E", "features": FEATURES_E, "dropped": PREV_CYCLE,
           "rows": {"train_fit": len(tr), "train_used": len(tr_s), "train_es": len(es), "cal_fit": len(cal)},
           "rows_by_cycles_seen_train_fit": tr.cycles_seen.value_counts().to_dict(),
           "best_iteration": clf.best_iteration, "seconds": round(time.time() - t0),
           "quantile": "copied from D"}
    (out / "experiment.json").write_text(json.dumps(log, indent=2, default=str))
    return log


def _load_dev(name: str) -> pd.DataFrame:
    cols = ["customer_id", "t", "cycle_index", "role", "p1_role", "cycles_seen", "already_event", "event_ahead", "event_at",
            "proj_3d", "general_granted_mb", "general_balance_est_mb", "social_granted_mb", "social_balance_est_mb",
            "scenario", "cv", "tenure_at_start", "history_days_full",
            *(f"{k}_next_{s}" for k in KINDS for s in ("mb", "ok"))]
    t = load_p1_table(name, cols)
    e = p1_dir(name) / "E"
    t = t.merge(pd.read_parquet(e / "mature_v2.parquet"), on=["customer_id", "t"], validate="one_to_one")
    return t.merge(pd.read_parquet(e / "predictions_dev.parquet"), on=["customer_id", "t"], validate="one_to_one")


def check(name: str) -> dict:
    """Validation (choice) and validation_late (shift: same customers, 3rd cycle), by cycle."""
    from takfi.evaluation.final_d import calibration, choose_thresholds, compare
    settings = load_settings()
    t = _load_dev(name)
    val = t[(t.p1_role == "validation") & t.mature_v2 & ~t.already_event].reset_index(drop=True)
    late = t[(t.role == "validation_late") & ~t.already_event].reset_index(drop=True)
    th = choose_thresholds(val, settings)
    out = {"thresholds": {f"{m}|{k}|{x}": v for (m, k, x), v in th.items()}}
    for nm, d in (("validation", val), ("validation_late", late)):
        cal, _ = calibration(d)
        cmp_ = compare(d, th, settings, resamples=300)
        out[nm] = {"calibration": cal,
                   "by_cycle": d.groupby("cycles_seen").agg(n=("p_cal", "size"), p=("p_cal", "mean"), y=("event_ahead", "mean")).round(3).to_dict(),
                   "comparison": cmp_}
    (p1_dir(name) / "E" / "check.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def test(name: str) -> dict:
    """POST-HOC: E on the test set that was already opened for D (p1/final_lock_d.json must exist)."""
    from takfi.evaluation.final_d import calibration, compare, quantiles, segments
    p1 = p1_dir(name)
    if not (p1 / "final_lock_d.json").exists():
        raise SystemExit("run the frozen D evaluation first: E is scored on test only after it")
    settings = load_settings()
    t = _load_dev(name)
    val = t[(t.p1_role == "validation") & t.mature_v2 & ~t.already_event].reset_index(drop=True)
    from takfi.evaluation.final_d import choose_thresholds
    th = choose_thresholds(val, settings)  # E's thresholds: validation only, as for D
    test_t = pd.read_parquet(p1 / "model_table_test.parquet")
    preds = predict_version(test_t, p1 / "E", FEATURES_E, FEATURES_D_QUANTILE)
    test_t = test_t.merge(preds, on=["customer_id", "t"], validate="one_to_one")
    ev = test_t[~test_t.already_event].reset_index(drop=True)
    cal, rel = calibration(ev)
    out = {"post_hoc": True, "note": __doc__.split("\n\n")[1].strip(), "thresholds": {f"{m}|{k}|{x}": v for (m, k, x), v in th.items()},
           "test": {"customers": int(ev.customer_id.nunique()), "cycles": int(ev.groupby(["customer_id", "cycle_index"]).ngroups), "snapshots": len(ev)},
           "comparison": compare(ev, th, settings), "calibration": cal,
           "reliability": [{"p_cal": str(r.p_cal), "n": int(r.n), "predicted": float(r.predicted), "observed": float(r.observed)} for r in rel.itertuples()],
           "quantiles": quantiles(ev), "segments": segments(ev, th)}
    (p1 / "E" / "test_posthoc.json").write_text(json.dumps(out, indent=2, default=str))
    preds.to_parquet(p1 / "E" / "predictions_test.parquet", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--step", choices=["train", "check", "test"], required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fn = {"train": train, "check": check, "test": test}[args.step]
    r = fn(args.name)
    short = lambda d: {k: v for k, v in d.items() if k not in ("features", "segments", "reliability")}
    print(json.dumps(short(r), indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()

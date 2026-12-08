"""P0 shadow path: the effect of the snapshot balance fix on the EXISTING classifier (no retraining).

    uv run python -m takfi.evaluation.p0_shadow --name n10000

Rebuilds snapshot features with the fixed snapshot.py for the validation / calibration customers
only (dev run, never a test customer), keeps the roles of the current table, predicts with the
current classifier and quantile models, and compares with the current features and predictions.
Writes model/p0_shadow/ only; the current table, models and predictions are not touched.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from takfi.evaluation.metrics import score
from takfi.features.model_features import ALL_FEATURES
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run, load_table, rows, run_rule_overrides, table_from
from takfi.models.train import load_settings, predict

ROLES = ("validation", "calibration", "validation_late")


def _summary(ev: pd.DataFrame, th: float) -> dict:
    y = ev.event_ahead.astype(int)
    out = {"rows": len(ev), "average_precision": average_precision_score(y, ev.p_cal),
           "brier": brier_score_loss(y, ev.p_cal)}
    out |= {f"at_{th}": score(ev, ev.p_cal >= th)}
    if "eligible_at_t" in ev:  # row level, eligibility from what was known at t
        e = ev[ev.eligible_at_t]
        ye = e.target_at_t.astype(int)
        out["row_level_eligible_at_t"] = {"rows": len(e), "positives": int(ye.sum()),
                                          "average_precision": average_precision_score(ye, e.p_cal),
                                          "brier": brier_score_loss(ye, e.p_cal)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    model_dir = OUTPUT_DIR / args.name / "model"
    out_dir = model_dir / "p0_shadow"
    out_dir.mkdir(exist_ok=True)

    cur = load_table(args.name)
    cur = cur[cur.role.isin(ROLES)]
    ids = set(cur.customer_id)
    run = load_dev_run(args.name)
    run = {k: (v[v.customer_id.isin(ids)] if "customer_id" in v.columns else v) for k, v in run.items()}
    fallback = run_rule_overrides(args.name).get("social_fallback_to_general", True)
    new = table_from(run, fallback)
    new.attrs = {}
    del run
    new = new.drop(columns="role").merge(cur[["customer_id", "t", "role"]], on=["customer_id", "t"], how="inner",
                                         validate="one_to_one")
    assert len(new) == len(cur), (len(new), len(cur))
    new.to_parquet(out_dir / "model_table_shadow.parquet", index=False)

    old_pred = pd.read_parquet(model_dir / "predictions_dev.parquet")
    new_pred = predict(new, model_dir)
    new_pred.to_parquet(out_dir / "predictions_shadow.parquet", index=False)

    key = ["customer_id", "t"]
    a = cur.merge(old_pred, on=key, how="left", validate="one_to_one").sort_values(key).reset_index(drop=True)
    b = new.merge(new_pred, on=key, how="left", validate="one_to_one").sort_values(key).reset_index(drop=True)
    assert (a.customer_id.to_numpy() == b.customer_id.to_numpy()).all() and (a.t.to_numpy() == b.t.to_numpy()).all()

    rep = {"what": "fixed snapshot features, current classifier and quantile models (no retraining)",
           "rows_compared": len(a), "roles": a.role.value_counts().to_dict()}
    changed = {}
    for c in ALL_FEATURES:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        d = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        if d.any():
            changed[c] = {"rows_changed": int(d.sum()), "share": float(d.mean()),
                          "mean_abs_diff": float(np.nanmean(np.abs(x[d] - y[d])))}
    rep["features_changed"] = changed
    bal = ~np.isclose(a.general_balance_est_mb.fillna(-1), b.general_balance_est_mb.fillna(-1))
    rep["general_balance_changed"] = {
        "rows": int(bal.sum()), "share": float(bal.mean()),
        "old_minus_new_mb_median": float((a.general_balance_est_mb - b.general_balance_est_mb)[bal].median()) if bal.any() else 0.0,
        "event_ahead_share_among_changed": float(a.event_ahead[bal].mean()) if bal.any() else None}
    rep["labels_identical"] = bool((a.event_ahead == b.event_ahead).all() and (a.already_event == b.already_event).all())
    rep["p_cal_changed_rows"] = int((~np.isclose(a.p_cal, b.p_cal)).sum())

    th = 0.91
    settings = load_settings()
    from takfi.evaluation.model_eval import matched
    res = {}
    for label, df in (("current features", a), ("fixed features (shadow)", b)):
        if "eligible_at_t" not in df and "eligible_at_t" in b:
            df = df.assign(eligible_at_t=b.eligible_at_t.to_numpy(), target_at_t=b.target_at_t.to_numpy())
        val = rows(df, "validation")
        r = _summary(val, th)
        _, chosen = matched(val, val, settings)
        r["threshold_far_0.10_reselected_on_validation"] = chosen[("model", "false_alert_rate", 0.10)]
        r["changed_rows_only"] = _summary(val[bal[val.index]], th) if bal[val.index].any() else None
        res[label] = r
    rep["validation"] = res
    rep["seconds"] = round(time.time() - t0)
    (out_dir / "p0_shadow.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()

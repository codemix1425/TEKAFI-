"""Phase 5 training. Uses train / validation / calibration only; the test set is never read here.

    uv run python -m takfi.models.train --name n10000                  # everything
    uv run python -m takfi.models.train --name n10000 --part quantile  # quantile models only; the
                                                                       # classifier files stay as they are

- classifier: LightGBM, target = general allowance exhausted before renewal (observed label),
  trained on ALL windows (censoring does not touch a yes/no label). Early stopping on validation.
- calibration: isotonic regression on the calibration customers.
- quantile models: P10 / P50 / P90 of usage in the NEXT 6 hours, for general and social, trained
  on periods that were observed (record arrived) and uncensored (balance left after the period),
  heavy customers before they run out included (features.model_features.next_period_targets).
- ablation: the classifier retrained without each feature group, scored on validation.
Outputs: data/generated/<run>/model/ (models, predictions) and experiments/<run>.json (settings,
row counts, iterations, feature list) so the run can be repeated.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from takfi.evaluation.metrics import pick_threshold, pr_curve
from takfi.features.model_features import ALL_FEATURES, GROUPS
from takfi.generator.config import CONFIG_DIR, ROOT
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import DEV_ROLES, load_table, rows

KINDS = ("general", "social")
PROB_GRID = np.round(np.concatenate([np.arange(0.02, 0.9, 0.02), np.arange(0.9, 0.995, 0.01)]), 3)


def load_settings() -> dict:
    return yaml.safe_load((CONFIG_DIR / "model.yaml").read_text(encoding="utf-8"))


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sample whole customers, so a customer is either fully in or out."""
    if len(df) <= n:
        return df
    ids = df.customer_id.unique()
    keep = np.random.default_rng(seed).permutation(ids)[: int(len(ids) * n / len(df))]
    return df[df.customer_id.isin(keep)]


def fit_classifier(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], cfg: dict, seed: int) -> lgb.Booster:
    params = {**cfg["params"], "seed": seed}
    dtrain = lgb.Dataset(train[features], train.event_ahead.astype(int))
    dvalid = lgb.Dataset(valid[features], valid.event_ahead.astype(int), reference=dtrain)
    return lgb.train(params, dtrain, cfg["num_boost_round"], valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(cfg["early_stopping"], verbose=False)])


def fit_quantile(train: pd.DataFrame, valid: pd.DataFrame, kind: str, alpha: float, cfg: dict, seed: int) -> lgb.Booster:
    target = f"{kind}_next_mb"
    params = {**cfg["params"], "alpha": alpha, "seed": seed}
    dtrain = lgb.Dataset(train[ALL_FEATURES], train[target])
    dvalid = lgb.Dataset(valid[ALL_FEATURES], valid[target], reference=dtrain)
    return lgb.train(params, dtrain, cfg["num_boost_round"], valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(cfg["early_stopping"], verbose=False)])


def uncensored(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Periods whose record arrived and whose demand was fully served."""
    return df[df[f"{kind}_next_ok"]]


def apply_calibration(p: np.ndarray, cal: dict) -> np.ndarray:
    return np.interp(p, cal["x"], cal["y"])


def predict_classifier(table: pd.DataFrame, model_dir: Path) -> pd.DataFrame:
    clf = lgb.Booster(model_file=str(model_dir / "classifier.txt"))
    cal = json.loads((model_dir / "calibration.json").read_text())
    out = pd.DataFrame({"customer_id": table.customer_id, "t": table.t})
    out["p_raw"] = clf.predict(table[ALL_FEATURES])
    out["p_cal"] = apply_calibration(out.p_raw.to_numpy(), cal)
    return out


def predict_quantiles(table: pd.DataFrame, model_dir: Path) -> pd.DataFrame:
    """Next-6-hour quantiles, raw and sorted (sorting fixes crossing: monotone rearrangement)."""
    out = pd.DataFrame({"customer_id": table.customer_id, "t": table.t})
    for kind in KINDS:
        q = np.column_stack([lgb.Booster(model_file=str(model_dir / f"quantile_{kind}_{a}.txt")).predict(table[ALL_FEATURES])
                             for a in (0.1, 0.5, 0.9)])
        for i, a in enumerate(("p10", "p50", "p90")):
            out[f"{kind}_{a}_raw"] = q[:, i]
        q = np.sort(np.clip(q, 0, None), axis=1)
        for i, a in enumerate(("p10", "p50", "p90")):
            out[f"{kind}_{a}"] = q[:, i]
    return out


def predict(table: pd.DataFrame, model_dir: Path) -> pd.DataFrame:
    """Predictions for the given rows. Development code passes the dev table (no test rows)."""
    return predict_classifier(table, model_dir).merge(predict_quantiles(table, model_dir), on=["customer_id", "t"])


def train_quantiles(name: str, table: pd.DataFrame, settings: dict, model_dir: Path, log: dict) -> None:
    seed = settings["seed"]
    q = settings["quantile"]
    train_rows, valid = rows(table, "train"), rows(table, "validation")
    log["quantile"] = {"target": "next 6 hours, observed and uncensored periods"}
    for kind in KINDS:
        tr_q = _sample(uncensored(train_rows, kind), q["max_train_rows"], seed)
        va_q = uncensored(valid, kind)
        for alpha in q["alphas"]:
            m = fit_quantile(tr_q, va_q, kind, alpha, q, seed)
            m.save_model(str(model_dir / f"quantile_{kind}_{alpha}.txt"))
            log["quantile"][f"{kind}_{alpha}"] = {"best_iteration": m.best_iteration, "train_rows_used": len(tr_q)}


def cycle_metrics_on(df: pd.DataFrame, risk: pd.Series, settings: dict) -> dict:
    """Validation-only summary used by the ablation: thresholds chosen and scored on the same rows."""
    curve = pr_curve(df, risk, PROB_GRID)
    out = {"average_precision": float(average_precision_score(df.event_ahead, risk))}
    th = pick_threshold(curve, false_alert_rate=0.20)
    out["recall_24h_at_far20"] = float(curve.set_index("threshold").recall_24h.get(th, np.nan)) if th is not None else 0.0
    th = pick_threshold(curve, recall_24h=0.90)
    out["far_at_recall90"] = float(curve.set_index("threshold").false_alert_rate.get(th, np.nan)) if th is not None else 1.0
    return out


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(name: str, skip_ablation: bool = False, part: str = "all") -> dict:
    """part="quantile": retrain only the quantile models and refresh the development predictions;
    the classifier and its calibration are left untouched (checked by hash)."""
    settings = load_settings()
    seed = settings["seed"]
    model_dir = OUTPUT_DIR / name / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    table = load_table(name)  # development table: no test rows
    train_rows, valid, calib = rows(table, "train"), rows(table, "validation"), rows(table, "calibration")
    print(f"table {table.shape} in {time.time() - t0:.0f}s; train {len(train_rows):,} rows", flush=True)
    c = settings["classifier"]

    if part == "quantile":
        log = json.loads((model_dir / "experiment.json").read_text())
        before = {f: _sha(model_dir / f) for f in ("classifier.txt", "calibration.json")}
        train_quantiles(name, table, settings, model_dir, log)
        assert before == {f: _sha(model_dir / f) for f in before}, "classifier files changed"
        log["classifier_files_sha256"] = before
        skip_ablation = True
    else:
        log = {"run": name, "started": datetime.now(timezone.utc).isoformat(), "settings": settings,
               "features": GROUPS, "rows": {"train": len(train_rows), "validation": len(valid), "calibration": len(calib)}}
        tr = _sample(train_rows, c["max_train_rows"], seed)
        clf = fit_classifier(tr, valid, ALL_FEATURES, c, seed)
        clf.save_model(str(model_dir / "classifier.txt"))
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(clf.predict(calib[ALL_FEATURES]), calib.event_ahead)
        (model_dir / "calibration.json").write_text(json.dumps({"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}))
        log["classifier"] = {"best_iteration": clf.best_iteration, "train_rows_used": len(tr),
                             "validation_brier_raw": float(brier_score_loss(valid.event_ahead, clf.predict(valid[ALL_FEATURES])))}
        print(f"classifier: {clf.best_iteration} trees ({time.time() - t0:.0f}s)", flush=True)
        train_quantiles(name, table, settings, model_dir, log)
    print(f"quantile models ({time.time() - t0:.0f}s)", flush=True)

    predict(table[table.role.isin(DEV_ROLES)], model_dir).to_parquet(model_dir / "predictions_dev.parquet", index=False)
    old = model_dir / "predictions.parquet"  # older file that also held test rows
    if old.exists():
        old.unlink()

    if not skip_ablation:
        a = settings["ablation"]
        tr_a = _sample(train_rows, a["max_train_rows"], seed)
        results = {}
        for drop in ["none", *a["groups"]]:
            feats = [f for f in ALL_FEATURES if drop == "none" or f not in GROUPS[drop]]
            m = fit_classifier(tr_a, valid, feats, c, seed)
            results[drop] = {"features": len(feats), "trees": m.best_iteration,
                             **cycle_metrics_on(valid, pd.Series(m.predict(valid[feats]), index=valid.index), settings)}
            print(f"ablation without {drop}: {results[drop]} ({time.time() - t0:.0f}s)", flush=True)
        log["ablation_validation"] = results

    log[f"seconds_{part}"] = round(time.time() - t0)
    try:
        log["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        log["git_commit"] = None
    (model_dir / "experiment.json").write_text(json.dumps(log, indent=2, default=str))
    exp = ROOT / "experiments"
    exp.mkdir(exist_ok=True)
    (exp / f"{name}.json").write_text(json.dumps(log, indent=2, default=str))
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--part", choices=["all", "quantile"], default="all")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    train(args.name, args.skip_ablation, args.part)


if __name__ == "__main__":
    main()

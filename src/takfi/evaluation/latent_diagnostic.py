"""DIAGNOSTIC ONLY (not a product model): how much is lost because we only observe served usage?

    uv run python -m takfi.evaluation.latent_diagnostic --name n10000

Same observed features as the product models, but the target is the synthetic LATENT demand
(simulation_truth), which a real operator never sees:
1. next 6 hours, general and social, trained on ALL train periods (censored ones included);
   compared with the product quantile models (observed, uncensored target) on validation, against
   the true demand, on uncensored and on censored periods.
2. total demand from t to renewal; compared with the old observed rate-to-renewal model, and with
   the Monte Carlo strategies on the validation stage rows (forecast_validation_rows.parquet).
If the latent model is much better, the observable target is the bottleneck; if it is also weak,
the future simply is not predictable from what is known at t (the information limit).
Artifacts: model/diagnostic_latent/ (never loaded by the product, not part of the freeze).
Early stopping uses the calibration customers; validation is only scored.
"""
import argparse
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from takfi.features.model_features import ALL_FEATURES
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run, load_table
from takfi.models.train import _sample, load_settings

ALPHAS = (0.1, 0.5, 0.9)


def to_renewal_truth(table: pd.DataFrame, truth_periods: pd.DataFrame) -> pd.Series:
    """True demand (general + social) from t to renewal for every row."""
    tp = truth_periods[["customer_id", "period_start", "general_demand_mb", "social_demand_mb"]].copy()
    tp["tot"] = tp.general_demand_mb.astype(float) + tp.social_demand_mb.astype(float)
    tp["period_start"] = tp.period_start.astype("datetime64[ns]")
    tp = tp.sort_values(["customer_id", "period_start"])
    tp["cum_before"] = tp.groupby("customer_id").tot.cumsum() - tp.tot
    total = tp.groupby("customer_id").tot.sum()

    def cum_at(x: pd.Series) -> np.ndarray:
        q = pd.DataFrame({"customer_id": table.customer_id.to_numpy(), "x": x.to_numpy().astype("datetime64[ns]"), "i": np.arange(len(table))})
        m = pd.merge_asof(q.sort_values("x"), tp[["customer_id", "period_start", "cum_before"]].sort_values("period_start"),
                          left_on="x", right_on="period_start", by="customer_id", direction="forward").sort_values("i")
        return np.where(m.cum_before.notna(), m.cum_before, m.customer_id.map(total)).astype(float)

    renewal = table.t + pd.to_timedelta(table.hours_left, unit="h")
    return pd.Series(cum_at(renewal) - cum_at(table.t), index=table.index)


def fit(train: pd.DataFrame, valid: pd.DataFrame, target: str, alpha: float, cfg: dict, seed: int) -> lgb.Booster:
    params = {**cfg["params"], "alpha": alpha, "seed": seed}
    tr, va = train[train[target].notna()], valid[valid[target].notna()]
    dtrain = lgb.Dataset(tr[ALL_FEATURES], tr[target])
    dvalid = lgb.Dataset(va[ALL_FEATURES], va[target], reference=dtrain)
    return lgb.train(params, dtrain, cfg["num_boost_round"], valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(cfg["early_stopping"], verbose=False)])


def band_metrics(y, lo, mid, hi) -> dict:
    y, lo, mid, hi = (np.asarray(a, float) for a in (y, lo, mid, hi))
    return {"rows": int(len(y)), "coverage_p10_p90": float(((lo <= y) & (y <= hi)).mean()),
            "pinball_p50": float(np.mean(0.5 * np.abs(y - mid))), "bias_p50 (pred - true)": float(np.mean(mid - y)),
            "mean_true": float(y.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    settings = load_settings()
    cfg, seed = settings["quantile"], settings["seed"]
    out_dir = OUTPUT_DIR / args.name / "model" / "diagnostic_latent"
    out_dir.mkdir(exist_ok=True)
    table = load_table(args.name)
    table = table[table.role.isin(["train", "calibration", "validation"]) & ~table.already_event].copy()
    run = load_dev_run(args.name)  # never loads a test customer
    table["total_true_to_renewal_mb"] = to_renewal_truth(table, run["truth_periods"])
    del run
    train = _sample(table[table.role == "train"], cfg["max_train_rows"], seed)
    cal, val = table[table.role == "calibration"], table[table.role == "validation"]
    preds = pd.read_parquet(OUTPUT_DIR / args.name / "model" / "predictions_dev.parquet")
    val = val.merge(preds, on=["customer_id", "t"], how="left", validate="one_to_one")

    report = {"what": "diagnostic only; latent (true) demand as target, observed features", "train_rows": len(train)}
    # 1. next 6 hours
    nxt = {}
    for kind in ("general", "social"):
        target = f"{kind}_true_next_mb"
        q = np.sort(np.column_stack([fit(train, cal, target, a, cfg, seed).predict(val[ALL_FEATURES]) for a in ALPHAS]), axis=1)
        y = val[target]
        has = y.notna().to_numpy()
        unc = val[f"{kind}_next_ok"].to_numpy(bool)
        present = val[f"{kind}_next_mb"].notna().to_numpy()
        res = {}
        # not "uncensored" = two different things: the balance reached 0 (record present; demand may or
        # may not have been fully served) or the record is missing (late or lost)
        for label, mask in (("uncensored periods (record present, balance left)", has & unc),
                            ("balance reached zero (record present)", has & ~unc & present),
                            ("missing record", has & ~present)):
            res[label] = {
                "product_model (observed target)": band_metrics(y[mask], *(val[f"{kind}_p{p}"][mask] for p in (10, 50, 90))),
                "latent_model (diagnostic)": band_metrics(y[mask], q[mask, 0], q[mask, 1], q[mask, 2])}
        nxt[kind] = res
    report["next_6h_vs_true_demand (validation)"] = nxt

    # 2. total demand to renewal
    target = "total_true_to_renewal_mb"
    boosters = {a: fit(train, cal, target, a, cfg, seed) for a in ALPHAS}
    for a, b in boosters.items():
        b.save_model(str(out_dir / f"latent_to_renewal_{a}.txt"))
    qv = np.sort(np.column_stack([boosters[a].predict(val[ALL_FEATURES]) for a in ALPHAS]), axis=1)
    from takfi.evaluation.forecast_eval import old_rate_method
    old = old_rate_method(val, OUTPUT_DIR / args.name / "model")
    y = val[target].to_numpy(float)
    ahead = val.event_ahead.to_numpy(bool)
    report["to_renewal_vs_true_demand (all validation rows)"] = {
        label: {"old observed rate model": band_metrics(y[m], *(old[f"old_rate_dem{p}"].to_numpy()[m] for p in (10, 50, 90))),
                "latent_model (diagnostic)": band_metrics(y[m], qv[m, 0], qv[m, 1], qv[m, 2])}
        for label, m in (("all", np.ones(len(y), bool)), ("exhaustion ahead", ahead), ("no exhaustion ahead", ~ahead))}

    rows_file = OUTPUT_DIR / args.name / "model" / "forecast_validation_rows.parquet"
    if rows_file.exists():  # same snapshots as the Monte Carlo comparison
        fr = pd.read_parquet(rows_file)
        fr = fr[fr.window28_src == "own"].merge(
            val[["customer_id", "t"]].assign(l10=qv[:, 0], l50=qv[:, 1], l90=qv[:, 2], y=y), on=["customer_id", "t"])
        te = np.isfinite(fr.truth_exhaust_h.to_numpy(float))
        strategies = sorted({c[:-6] for c in fr.columns if c.endswith("_dem50")} - {"old_rate"})
        res = {}
        for label, m in (("all", np.ones(len(fr), bool)), ("exhausting (truth)", te)):
            yy = fr.truth_demand.to_numpy(float)[m]
            res[label] = {"latent_model (diagnostic)": band_metrics(yy, fr.l10[m], fr.l50[m], fr.l90[m]),
                          "old observed rate model": band_metrics(yy, *(fr[f"old_rate_dem{p}"][m] for p in (10, 50, 90))),
                          **{f"monte_carlo {s}": band_metrics(yy, *(fr[f"{s}_dem{p}"][m] for p in (10, 50, 90))) for s in strategies}}
        report["to_renewal_on_monte_carlo_validation_rows (unweighted)"] = res
    report["seconds"] = round(time.time() - t0)
    (OUTPUT_DIR / args.name / "model" / "latent_diagnostic.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

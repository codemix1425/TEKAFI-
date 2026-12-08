"""P2.1: censoring-aware cumulative demand (qimp). Only the training TARGET changes from qsep.

    uv run python -m takfi.models.p21 --name n10000 --step targets   # p21/targets.parquet + imputation_info.json
    uv run python -m takfi.models.p21 --name n10000 --step train     # qimp models + p21/predictions.parquet

Period-level decomposition of every window (configs/p21.yaml):
- exact:     arrived, the kind's balance > 0 at the end of the period -> served = demand
- censored:  arrived, the kind's balance at 0 (exhaustion) -> demand >= served, unknown above;
             imputed from the same customer's uncensored demand of that kind in the same 6-hour
             slot (7 days before, 28 if < 3 donors, all earlier history if none), draw >= served
- lower:     censored with no donor >= served -> the served amount (a lower bound), flagged
- lost:      the record never arrived (observation layer, independent of the balance) ->
             unconditional draw from the same donors, flagged separately; no donor -> window missing
Windows whose record arrived after the cutoff stay out for fit roles (time only), as in P2.
Observed data only: the hidden demand / intent is read ONLY by `imputation_diagnostics`.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import yaml

from takfi.generator.config import CONFIG_DIR
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run, split_groups
from takfi.models.p1 import a_reference, fit_rows, load_p1_table, peak_mb
from takfi.models.p2 import FEATURES, KINDS, _fit, hz_names, load_p2, p2_dir
from takfi.models.train import _sample, load_settings

DAY_NS = 24 * 3600 * 10**9
EXACT, CENSORED, LOWER, LOST, LOST_NONE = 0, 1, 2, 3, 4   # imputation flags


def load_p21() -> dict:
    return yaml.safe_load((CONFIG_DIR / "p21.yaml").read_text(encoding="utf-8"))


def p21_dir(name: str):
    d = OUTPUT_DIR / name / "p21"
    d.mkdir(exist_ok=True)
    return d


def censored_masks(rec: pd.DataFrame, unl: np.ndarray, fb: np.ndarray) -> dict:
    """Arrived periods whose balance of that kind is 0 at the end (usage capped by the balance)."""
    lost = rec.record_available_at.isna().to_numpy()
    gb = rec.general_balance_mb.astype(float).to_numpy()
    sb = rec.social_balance_mb.astype(float).to_numpy()
    return {"general": ~(gb > 0) & ~lost, "social": ~(unl | (sb > 0) | (fb & (gb > 0))) & ~lost, "lost": lost}


def impute_customer(ps: np.ndarray, used: np.ndarray, cens: np.ndarray, lost: np.ndarray, rng: np.random.Generator,
                    days: int = 7, days_fb: int = 28, min_donors: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """One customer, one kind, periods sorted by time. ps: period starts (int ns). Returns the
    demand series (exact / imputed, NaN = lost without donor) and the flag per period."""
    out = np.where(cens | lost, np.nan, used.astype(float))
    flag = np.full(len(ps), EXACT, np.int8)
    slot = (ps // (6 * 3600 * 10**9)) % 4
    donor = ~cens & ~lost
    for i in np.flatnonzero(cens | lost):
        same = donor & (slot == slot[i]) & (ps < ps[i])
        cand = np.flatnonzero(same & (ps >= ps[i] - days * DAY_NS))
        if len(cand) < min_donors:
            cand = np.flatnonzero(same & (ps >= ps[i] - days_fb * DAY_NS))
        if len(cand) == 0:
            cand = np.flatnonzero(same)
        vals = used[cand].astype(float)
        if lost[i]:
            if len(vals):
                out[i], flag[i] = vals[rng.integers(len(vals))], LOST
            else:
                flag[i] = LOST_NONE
            continue
        served = float(used[i])
        ok = vals[vals >= served]
        if len(ok):
            out[i], flag[i] = ok[rng.integers(len(ok))], CENSORED
        else:
            out[i], flag[i] = served, LOWER
    return out, flag


def impute_all(rec: pd.DataFrame, unl: np.ndarray, fb: np.ndarray, cfg: dict) -> pd.DataFrame:
    """rec sorted by customer and period. Columns imp_{kind} and flag_{kind}."""
    ic = cfg["imputation"]
    rng = np.random.default_rng(ic["seed"])
    m = censored_masks(rec, unl, fb)
    ps = rec.period_start.to_numpy().astype("datetime64[ns]").astype(np.int64)
    bounds = np.flatnonzero(np.r_[True, rec.customer_id.to_numpy()[1:] != rec.customer_id.to_numpy()[:-1], True])
    out = {}
    for k in KINDS:
        used = rec[f"{k}_used_mb"].astype(float).fillna(0).to_numpy()
        imp, flag = np.empty(len(rec)), np.empty(len(rec), np.int8)
        for a, b in zip(bounds[:-1], bounds[1:]):
            imp[a:b], flag[a:b] = impute_customer(ps[a:b], used[a:b], m[k][a:b], m["lost"][a:b], rng,
                                                  ic["donor_days"], ic["donor_days_fallback"], ic["min_donors"])
        out[f"imp_{k}"], out[f"flag_{k}"] = imp, flag
    return pd.DataFrame(out, index=rec.index)


def imputed_windows(rec: pd.DataFrame, imp: pd.DataFrame, tab: pd.DataFrame, idx: np.ndarray, cut, cfg2: dict) -> pd.DataFrame:
    """cum_imp_{kind}_{h}: sum of the imputed demand over the window; NaN if a lost period has no
    donor, or (fit roles) a record arrived after the cutoff. Plus the share of imputed demand."""
    fit = tab.role.isin(["train", "validation", "calibration"]).to_numpy()
    after_cut = ~(rec.record_available_at <= cut).fillna(False).to_numpy() & rec.record_available_at.notna().to_numpy()

    def prefix(x):
        return np.concatenate([[0.0], np.cumsum(np.asarray(x, float))])

    P = {"late": prefix(after_cut)}
    for k in KINDS:
        v = imp[f"imp_{k}"].to_numpy(float)
        P[f"nan_{k}"] = prefix(np.isnan(v))
        P[f"imp_{k}"] = prefix(np.nan_to_num(v))
        P[f"filled_{k}"] = prefix(np.where(imp[f"flag_{k}"].to_numpy() != EXACT, np.nan_to_num(v), 0))
    hl = tab.hours_left.to_numpy(float)
    out = pd.DataFrame({"customer_id": tab.customer_id, "t": tab.t})
    for h, nm in zip(cfg2["horizons_h"] + [None], hz_names(cfg2)):
        hh = hl if h is None else np.minimum(h, hl)
        n = np.ceil(hh / 6).astype(np.int64)
        a, b = idx, idx + n
        assert (b <= len(rec)).all() and (rec.customer_id.to_numpy()[np.maximum(b - 1, a)] == tab.customer_id.to_numpy()).all()
        w = lambda key: P[key][b] - P[key][a]
        late = fit & (w("late") > 0)
        for k in KINDS:
            bad = late | (w(f"nan_{k}") > 0)
            tot = w(f"imp_{k}")
            out[f"cum_imp_{k}_{nm}"] = np.where(bad, np.nan, tot).astype("float32")
            out[f"imp_share_{k}_{nm}"] = np.where(bad | (tot <= 0), np.nan, w(f"filled_{k}") / np.maximum(tot, 1e-9)).astype("float32")
    return out


def imputation_diagnostics(rec: pd.DataFrame, imp: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """SIMULATION ONLY (hidden demand): error of the imputed periods, and whether record loss
    depends on demand (MCAR check). Never feeds a model."""
    t = rec[["customer_id", "period_start"]].merge(truth, on=["customer_id", "period_start"], how="left", validate="one_to_one")
    out = {}
    names = {EXACT: "exact", CENSORED: "censored_imputed", LOWER: "censored_lower_bound", LOST: "lost_imputed", LOST_NONE: "lost_no_donor"}
    for k in KINDS:
        y = t[f"{k}_demand_mb"].to_numpy(float)
        v, f = imp[f"imp_{k}"].to_numpy(float), imp[f"flag_{k}"].to_numpy()
        r = {}
        for code, nm in names.items():
            s = f == code
            if not s.any():
                continue
            e = v[s] - y[s]
            r[nm] = {"periods": int(s.sum()), "share": round(float(s.mean()), 5),
                     "mean_error_mb (imputed - true)": None if np.isnan(e).all() else round(float(np.nanmean(e)), 2),
                     "mean_true_mb": round(float(np.nanmean(y[s])), 2),
                     "mean_abs_error_mb": None if np.isnan(e).all() else round(float(np.nanmean(np.abs(e))), 2)}
        out[k] = r
    y = t.general_demand_mb.to_numpy(float) + t.social_demand_mb.to_numpy(float)
    lost = rec.record_available_at.isna().to_numpy()
    dec = pd.qcut(pd.Series(y).rank(method="first"), 10, labels=False)
    out["loss_rate_by_true_demand_decile"] = pd.Series(lost).groupby(dec.to_numpy()).mean().round(5).tolist()
    return out


def build_targets(name: str) -> dict:
    t0 = time.time()
    cfg, cfg2 = load_p21(), load_p2()
    tab = load_p1_table(name, ["customer_id", "t", "role", "hours_left", "social_unlimited", "social_fallback"])
    run = load_dev_run(name)
    _, cut = split_groups(name)
    rec = run["usage_records"].sort_values(["customer_id", "period_start"]).reset_index(drop=True)
    truth = run["truth_periods"][["customer_id", "period_start", "general_demand_mb", "social_demand_mb"]]
    del run
    unl = rec.customer_id.map(tab.groupby("customer_id").social_unlimited.first()).astype(float).fillna(0).to_numpy(bool)
    fb = rec.customer_id.map(tab.groupby("customer_id").social_fallback.first()).fillna(True).to_numpy(bool)
    imp = impute_all(rec, unl, fb, cfg)
    pos = pd.Series(np.arange(len(rec)), index=pd.MultiIndex.from_frame(rec[["customer_id", "period_start"]]))
    idx = pos.reindex(pd.MultiIndex.from_frame(tab[["customer_id", "t"]])).to_numpy().astype(np.int64)
    out = imputed_windows(rec, imp, tab, idx, cut, cfg2)
    out.to_parquet(p21_dir(name) / "targets.parquet", index=False)
    info = {"rows": len(out), "seconds": round(time.time() - t0), "peak_mb": round(peak_mb()),
            "windows_missing_share": {c[len("cum_imp_"):]: round(float(out[c].isna().mean()), 4) for c in out if c.startswith("cum_imp_")},
            "diagnostics_hidden_demand (simulation only)": imputation_diagnostics(rec, imp, truth)}
    (p21_dir(name) / "imputation_info.json").write_text(json.dumps(info, indent=2))
    return info


def train(name: str) -> dict:
    """qimp: the qsep recipe (same features, sample, settings, seed) on the imputed targets."""
    a_reference(name)
    t0 = time.time()
    cfg, cfg2, q = load_p21(), load_p2(), load_settings()["quantile"]
    names = hz_names(cfg2)
    out = p21_dir(name) / "models"
    out.mkdir(exist_ok=True)
    xy = load_p1_table(name).merge(pd.read_parquet(p21_dir(name) / "targets.parquet"), on=["customer_id", "t"],
                                   how="left", validate="one_to_one")
    tr, es = fit_rows(xy, "train_fit"), fit_rows(xy, "train_es")
    trs = _sample(tr, cfg["fit_sample"], cfg["seed"])
    log = {"features": len(FEATURES), "models": {}}
    for k in KINDS:
        for nm in names:
            y = f"cum_imp_{k}_{nm}"
            a_t, a_e = trs[trs[y].notna()], es[es[y].notna()]
            for a in cfg["quantiles"]:
                m = _fit(a_t, a_e, FEATURES, y, {**q["params"], "alpha": a}, q["num_boost_round"], q["early_stopping"], cfg["seed"])
                m.save_model(str(out / f"qimp_{k}_{nm}_{a}.txt"))
                log["models"][f"{k}_{nm}_{a}"] = {"trees": m.best_iteration, "rows": len(a_t)}
    log["train_seconds"] = round(time.time() - t0)
    t1 = time.time()
    import lightgbm as lgb
    keep = xy.p1_role.isin(["validation", "cal_fit"]) & xy.label_mature
    df = xy[keep].reset_index(drop=True)
    res = pd.DataFrame({"customer_id": df.customer_id.to_numpy(), "t": df.t.to_numpy()})
    for k in KINDS:
        Q = np.stack([np.column_stack([lgb.Booster(model_file=str(out / f"qimp_{k}_{nm}_{a}.txt")).predict(df[FEATURES])
                                       for a in cfg["quantiles"]]) for nm in names], axis=1)
        Q = np.maximum.accumulate(np.sort(np.clip(Q, 0, None), axis=2), axis=1)   # no crossing, non-decreasing in h
        for i, nm in enumerate(names):
            for j, a in enumerate(cfg["quantiles"]):
                res[f"qimp_{k}_{nm}_{a}"] = Q[:, i, j].astype("float32")
    res.to_parquet(p21_dir(name) / "predictions.parquet", index=False)
    log["predict_seconds"] = round(time.time() - t1)
    log["peak_mb_process"] = round(peak_mb())
    (p21_dir(name) / "train_log.json").write_text(json.dumps(log, indent=2))
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--step", choices=["targets", "train"], required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = build_targets(args.name) if args.step == "targets" else train(args.name)
    print(json.dumps({k: v for k, v in res.items() if k != "models"}, indent=2, default=str))


if __name__ == "__main__":
    main()

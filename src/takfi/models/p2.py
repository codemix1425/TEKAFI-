"""P2: direct multi-horizon exhaustion probabilities, time to exhaustion, and cumulative demand.

    uv run python -m takfi.models.p2 --name n10000 --step targets   # p2/targets.parquet
    uv run python -m takfi.models.p2 --name n10000 --step train     # all P2 models + predictions

Deployable targets (observed data only):
- y_h: the first OBSERVED exhaustion (labels.py) happens within min(h, time to renewal) of t.
  "renewal" = before renewal (= the classifier's target). Never the deficit.
- cum_{kind}_h: observed usage from t to t + min(h, time to renewal). Status per window:
  ok = every record present and no period censored; censored = a period's balance reached 0
  (usage capped, demand unknown); missing = a record lost (or, for fit roles, arrived after the
  cutoff): NEVER read as zero. Models are fitted on ok windows only; the bias this causes is
  measured against the hidden demand (simulation only).
- true_{kind}_h: hidden simulated demand over the same window: diagnostics only, never a
  feature or a target of a deployable model.
Models (features = version D's quantile list: 46 base + "pattern"):
- sep:    one LightGBM classifier per horizon 6..168 h; "renewal" = version D's classifier (not
          retrained); isotonic per horizon on cal_fit; monotone in h by construction afterwards.
- cond:   one classifier on snapshots x horizon grid, horizon as a feature with a monotone constraint.
- hazard: discrete-time hazard over intervals, survival = product of (1 - hazard).
- qsep / qcond: cumulative demand P10/P50/P90 per horizon (separate) or horizon-conditioned (no
          monotone constraint: not allowed with the quantile objective; order imposed after prediction).
- latent (diagnostic only): same as qsep on the hidden demand, all windows.
"""
import argparse
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression

from takfi.features.model_features import ALL_FEATURES, P1_GROUPS
from takfi.generator.config import CONFIG_DIR
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run, split_groups
from takfi.models.p1 import a_reference, fit_rows, load_p1_table, p1_dir, peak_mb
from takfi.models.train import _sample, load_settings

FEATURES = ALL_FEATURES + P1_GROUPS["pattern"]  # version D's quantile features
KINDS = ("general", "social")
H_NS = 6 * 3600 * 10**9


def load_p2() -> dict:
    return yaml.safe_load((CONFIG_DIR / "p2.yaml").read_text(encoding="utf-8"))


def p2_dir(name: str):
    d = OUTPUT_DIR / name / "p2"
    d.mkdir(exist_ok=True)
    return d


def hz_names(cfg: dict) -> list[str]:
    return [f"{h}h" for h in cfg["horizons_h"]] + ["renewal"]


# ------------------------------------------------------------------ targets
def horizon_targets(rec: pd.DataFrame, tab: pd.DataFrame, idx: np.ndarray, cut, cfg: dict) -> pd.DataFrame:
    """rec: records sorted by customer and period (with hidden demand columns); tab: snapshots;
    idx: position in rec of each snapshot's own period. A window with a lost record (or, for fit
    roles, a record that arrived after the cut) is MISSING (NaN), never zero; a window where the
    allowance of that kind ran out in an arrived record is CENSORED (usage below demand)."""
    fit = tab.role.isin(["train", "validation", "calibration"]).to_numpy()
    avail = rec.record_available_at
    lost = avail.isna().to_numpy()
    after_cut = ~(avail <= cut).fillna(False).to_numpy()
    gb, sb = rec.general_balance_mb.astype(float).to_numpy(), rec.social_balance_mb.astype(float).to_numpy()
    cust_unl = tab.groupby("customer_id").social_unlimited.first()
    cust_fb = tab.groupby("customer_id").social_fallback.first()
    unl = rec.customer_id.map(cust_unl).fillna(False).to_numpy(bool)
    fb = rec.customer_id.map(cust_fb).fillna(True).to_numpy(bool)
    cens = {"general": ~(gb > 0) & ~lost,
            "social": ~(unl | (sb > 0) | (fb & (gb > 0))) & ~lost}

    def prefix(x):
        return np.concatenate([[0.0], np.cumsum(np.nan_to_num(np.asarray(x, float)))])

    P = {"lost": prefix(lost), "late": prefix(after_cut & ~lost)}
    for k in KINDS:
        P[f"used_{k}"] = prefix(rec[f"{k}_used_mb"])
        P[f"cens_{k}"] = prefix(cens[k])
        P[f"true_{k}"] = prefix(rec[f"{k}_demand_mb"])

    hl = tab.hours_left.to_numpy(float)
    T = ((tab.event_at - tab.t).dt.total_seconds() / 3600).to_numpy(float)  # NaN = no exhaustion before renewal
    out = pd.DataFrame({"customer_id": tab.customer_id, "t": tab.t, "T_obs": T, "hours_left": hl})
    for h, nm in zip(cfg["horizons_h"] + [None], hz_names(cfg)):
        hh = hl if h is None else np.minimum(h, hl)
        out[f"y_{nm}"] = np.nan_to_num(T, nan=np.inf) < hh
        n = np.ceil(hh / 6).astype(np.int64)
        a, b = idx, idx + n
        assert (b <= len(rec)).all() and (rec.customer_id.to_numpy()[np.maximum(b - 1, a)] == tab.customer_id.to_numpy()).all()
        w = lambda key: P[key][b] - P[key][a]
        miss = (w("lost") > 0) | (fit & (w("late") > 0))
        for k in KINDS:
            c = w(f"cens_{k}") > 0
            out[f"cum_{k}_{nm}"] = np.where(miss, np.nan, w(f"used_{k}")).astype("float32")
            out[f"status_{k}_{nm}"] = np.where(miss, "missing", np.where(c, "censored", "ok"))
            out[f"true_{k}_{nm}"] = w(f"true_{k}").astype("float32")
    return out


def build_targets(name: str) -> dict:
    """Per snapshot of the P1 table: horizon labels, observed cumulative usage and its status, and
    the hidden demand over the same windows (diagnostics)."""
    t0 = time.time()
    cfg = load_p2()
    tab = load_p1_table(name, ["customer_id", "t", "cycle_index", "role", "p1_role", "hours_left", "event_at",
                               "already_event", "eligible_at_t", "label_mature", "social_unlimited", "social_fallback"])
    run = load_dev_run(name)
    _, cut = split_groups(name)
    rec = run["usage_records"].sort_values(["customer_id", "period_start"]).reset_index(drop=True)
    tp = run["truth_periods"][["customer_id", "period_start", "general_demand_mb", "social_demand_mb"]]
    rec = rec.merge(tp, on=["customer_id", "period_start"], how="left", validate="one_to_one")
    del run
    # global position of every snapshot's own period (snapshot t = start of that period)
    pos = pd.Series(np.arange(len(rec)), index=pd.MultiIndex.from_frame(rec[["customer_id", "period_start"]]))
    idx = pos.reindex(pd.MultiIndex.from_frame(tab[["customer_id", "t"]])).to_numpy()
    assert not np.isnan(idx.astype(float)).any()
    idx = idx.astype(np.int64)

    out = horizon_targets(rec, tab, idx, cut, cfg)
    out.to_parquet(p2_dir(name) / "targets.parquet", index=False)
    info = {"rows": len(out), "seconds": round(time.time() - t0), "peak_mb": round(peak_mb())}
    for nm in hz_names(cfg):
        for k in KINDS:
            s = out[f"status_{k}_{nm}"]
            info[f"status_{k}_{nm}"] = s.value_counts(normalize=True).round(4).to_dict()
    (p2_dir(name) / "targets_info.json").write_text(json.dumps(info, indent=2))
    return info


def load_xy(name: str) -> pd.DataFrame:
    """P1 table (features, roles, labels) + P2 targets, aligned on (customer_id, t)."""
    tab = load_p1_table(name)
    tg = pd.read_parquet(p2_dir(name) / "targets.parquet")
    tab = tab.merge(tg.drop(columns=["hours_left"]), on=["customer_id", "t"], how="left", validate="one_to_one")
    return tab


# ------------------------------------------------------------------ helpers
def _fit(train, valid, feats, target, params, rounds, es, seed, monotone=None, weight=None):
    p = {**params, "seed": seed}
    if monotone is not None:
        p["monotone_constraints"] = monotone
        p["monotone_constraints_method"] = "advanced"
    dtrain = lgb.Dataset(train[feats], train[target], weight=weight)
    dvalid = lgb.Dataset(valid[feats], valid[target], reference=dtrain)
    return lgb.train(p, dtrain, rounds, valid_sets=[dvalid], callbacks=[lgb.early_stopping(es, verbose=False)])


def _iso(p, y) -> dict:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
    return {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}


def monotone_cdf(F: np.ndarray, p_renewal: np.ndarray, hl: np.ndarray, horizons: list) -> np.ndarray:
    """Columns = horizons (ascending) then renewal. Caps every horizon at P(before renewal), makes
    the curve non-decreasing, and sets horizons at or past renewal to P(before renewal)."""
    F = np.minimum(F, p_renewal[:, None])
    F = np.maximum.accumulate(F, axis=1)
    for j, h in enumerate(horizons):
        F[:, j] = np.where(h >= hl, p_renewal, F[:, j])
    return np.maximum.accumulate(F, axis=1)


def stack(df: pd.DataFrame, grid: list, extra_renewal: bool = True) -> pd.DataFrame:
    """Snapshots x horizons with h_eff = min(h, hours_left) and its share of the time left."""
    parts = []
    hs = list(grid) + ([None] if extra_renewal else [])
    for h in hs:
        hl = df.hours_left.to_numpy(float)
        he = hl if h is None else np.minimum(h, hl)
        parts.append(df.assign(h_eff=he, h_frac=he / np.maximum(hl, 1e-9), h_tag=-1 if h is None else h))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------ classification
def train_classifiers(name: str, xy: pd.DataFrame, out) -> dict:
    cfg, settings = load_p2(), load_settings()
    seed, c = cfg["seed"], settings["classifier"]
    H, names = cfg["horizons_h"], hz_names(cfg)
    tr, es, cal = fit_rows(xy, "train_fit"), fit_rows(xy, "train_es"), fit_rows(xy, "cal_fit")
    log = {}
    # sep
    t0 = time.time()
    sep = {}
    for h, nm in zip(H, names):
        m = _fit(tr, es, FEATURES, f"y_{nm}", c["params"], c["num_boost_round"], c["early_stopping"], seed)
        m.save_model(str(out / f"sep_{nm}.txt"))
        sep[nm] = {"trees": m.best_iteration, "iso": _iso(m.predict(cal[FEATURES]), cal[f"y_{nm}"].astype(int))}
    (out / "sep_calibration.json").write_text(json.dumps(sep))
    log["sep"] = {"seconds": round(time.time() - t0), "trees": {k: v["trees"] for k, v in sep.items()}}
    # cond
    t0 = time.time()
    grid = cfg["conditioned_grid_h"]
    trs = _sample(tr, cfg["max_fit_snapshots"], seed)
    st, se = stack(trs, grid), stack(_sample(es, cfg["max_fit_snapshots"] // 3, seed), grid)
    for s in (st, se):
        T = s.T_obs.fillna(np.inf).to_numpy()
        s["y"] = (T < s.h_eff.to_numpy()).astype(int)
    feats = FEATURES + ["h_eff", "h_frac"]
    mono = [0] * len(FEATURES) + [1, 1]
    m = _fit(st, se, feats, "y", c["params"], c["num_boost_round"], c["early_stopping"], seed, mono)
    m.save_model(str(out / "cond.txt"))
    sc = stack(cal, grid)
    sc["y"] = (sc.T_obs.fillna(np.inf).to_numpy() < sc.h_eff.to_numpy()).astype(int)
    (out / "cond_calibration.json").write_text(json.dumps(_iso(m.predict(sc[feats]), sc.y)))
    log["cond"] = {"seconds": round(time.time() - t0), "trees": m.best_iteration, "stacked_rows": len(st)}
    # hazard
    t0 = time.time()
    hp_tr, hp_es = person_periods(trs, cfg), person_periods(_sample(es, cfg["max_fit_snapshots"] // 3, seed), cfg)
    hfeats = FEATURES + ["iv_start", "iv_len", "iv_start_frac"]
    m = _fit(hp_tr, hp_es, hfeats, "y", c["params"], c["num_boost_round"], c["early_stopping"], seed)
    m.save_model(str(out / "hazard.txt"))
    log["hazard"] = {"seconds": round(time.time() - t0), "trees": m.best_iteration, "person_periods": len(hp_tr)}
    return log


def person_periods(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Discrete-time hazard rows: one per interval the snapshot is still at risk in (event not
    before the interval start, interval start before renewal). y = event inside the interval.
    An event that already happened but was not visible at t falls in the first interval."""
    edges = cfg["hazard_intervals_h"]
    hl = df.hours_left.to_numpy(float)
    T = np.maximum(df.T_obs.fillna(np.inf).to_numpy(float), 0)
    parts = []
    for j, a in enumerate(edges):
        b = np.minimum(edges[j + 1] if j + 1 < len(edges) else np.inf, hl)
        at_risk = (T >= a) & (a < hl)
        if not at_risk.any():
            continue
        p = df[at_risk].assign(iv_start=float(a), iv_len=(b - a)[at_risk], iv_start_frac=(a / np.maximum(hl, 1e-9))[at_risk])
        p["y"] = (T[at_risk] < b[at_risk]).astype(int)
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def hazard_cdf(model: lgb.Booster, df: pd.DataFrame, cfg: dict, points: np.ndarray) -> np.ndarray:
    """F(h) at `points` (hours, columns) for every row: survival over the intervals, constant hazard
    rate inside an interval (fraction of the interval's hazard)."""
    edges = cfg["hazard_intervals_h"]
    hl = df.hours_left.to_numpy(float)
    n = len(df)
    hz = []
    for j, a in enumerate(edges):
        b = np.minimum(edges[j + 1] if j + 1 < len(edges) else np.inf, hl)
        x = df[FEATURES].assign(iv_start=float(a), iv_len=np.maximum(b - a, 1e-9), iv_start_frac=a / np.maximum(hl, 1e-9))
        hz.append((a, b, np.clip(model.predict(x[FEATURES + ["iv_start", "iv_len", "iv_start_frac"]]), 0, 1 - 1e-9)))
    logS = np.zeros((n, len(points)))
    for a, b, h in hz:
        length = np.maximum(b - a, 1e-9)
        for k, pt in enumerate(points):
            pt_ = np.minimum(pt, hl)
            frac = np.clip((pt_ - a) / length, 0, 1) * (a < hl)
            logS[:, k] += frac * np.log1p(-h)
    return 1 - np.exp(logS)


# ------------------------------------------------------------------ quantile regression
def train_quantiles(name: str, xy: pd.DataFrame, out) -> dict:
    cfg, settings = load_p2(), load_settings()
    seed, q = cfg["seed"], settings["quantile"]
    names = hz_names(cfg)
    tr, es = fit_rows(xy, "train_fit"), fit_rows(xy, "train_es")
    trs = _sample(tr, 300_000, seed)
    log = {"qsep": {}, "qcond": {}, "latent": {}}
    t0 = time.time()
    for k in KINDS:
        for nm in names:
            ok_t, ok_e = trs[trs[f"status_{k}_{nm}"] == "ok"], es[es[f"status_{k}_{nm}"] == "ok"]
            for a in cfg["quantiles"]:
                m = _fit(ok_t, ok_e, FEATURES, f"cum_{k}_{nm}", {**q["params"], "alpha": a}, q["num_boost_round"], q["early_stopping"], seed)
                m.save_model(str(out / f"qsep_{k}_{nm}_{a}.txt"))
                log["qsep"][f"{k}_{nm}_{a}"] = {"trees": m.best_iteration, "rows": len(ok_t)}
    log["qsep_seconds"] = round(time.time() - t0)
    # conditioned: one model per kind x quantile, horizon as a feature
    t0 = time.time()
    H = cfg["horizons_h"]
    for k in KINDS:
        def stacked(df):
            parts = []
            for h, nm in zip(H + [None], names):
                d = df[df[f"status_{k}_{nm}"] == "ok"]
                hl = d.hours_left.to_numpy(float)
                he = hl if h is None else np.minimum(h, hl)
                parts.append(d[FEATURES].assign(h_eff=he, h_frac=he / np.maximum(hl, 1e-9), y=d[f"cum_{k}_{nm}"].to_numpy()))
            return pd.concat(parts, ignore_index=True)
        st = stacked(_sample(tr, cfg["max_fit_snapshots"], seed))
        se = stacked(_sample(es, cfg["max_fit_snapshots"] // 3, seed))
        for a in cfg["quantiles"]:
            m = _fit(st, se, FEATURES + ["h_eff", "h_frac"], "y", {**q["params"], "alpha": a}, q["num_boost_round"],
                     q["early_stopping"], seed)  # LightGBM refuses monotone constraints with the quantile
            # objective: order over horizons is imposed after prediction (sort + running max), see predict_all
            m.save_model(str(out / f"qcond_{k}_{a}.txt"))
            log["qcond"][f"{k}_{a}"] = {"trees": m.best_iteration, "stacked_rows": len(st)}
    log["qcond_seconds"] = round(time.time() - t0)
    # latent (diagnostic only): hidden demand, ALL windows (no censoring in the hidden demand)
    t0 = time.time()
    for k in KINDS:
        for nm in names:
            for a in cfg["quantiles"]:
                m = _fit(trs, es, FEATURES, f"true_{k}_{nm}", {**q["params"], "alpha": a}, q["num_boost_round"], q["early_stopping"], seed)
                m.save_model(str(out / f"latent_{k}_{nm}_{a}.txt"))
                log["latent"][f"{k}_{nm}_{a}"] = {"trees": m.best_iteration}
    log["latent_seconds"] = round(time.time() - t0)
    return log


# ------------------------------------------------------------------ prediction
def predict_all(name: str, df: pd.DataFrame, out) -> pd.DataFrame:
    """Every P2 model on the given rows: horizon probabilities (sep / cond / hazard) on the horizon
    grid, plus a fine CDF for dates, and cumulative demand quantiles (qsep / qcond / latent)."""
    cfg = load_p2()
    H, names = cfg["horizons_h"], hz_names(cfg)
    hl = df.hours_left.to_numpy(float)
    res = pd.DataFrame({"customer_id": df.customer_id.to_numpy(), "t": df.t.to_numpy()})
    p_ren = df.p_cal_D.to_numpy(float)  # version D's classifier = the "renewal" horizon (not retrained)
    # sep
    cal = json.loads((out / "sep_calibration.json").read_text())
    F = np.column_stack([np.interp(lgb.Booster(model_file=str(out / f"sep_{nm}.txt")).predict(df[FEATURES]),
                                   cal[nm]["iso"]["x"], cal[nm]["iso"]["y"]) for nm in names[:-1]] + [p_ren])
    F = monotone_cdf(F, p_ren, hl, H + [np.inf])
    for j, nm in enumerate(names):
        res[f"sep_F_{nm}"] = F[:, j]
    # cond (on its own grid, renewal from the model itself)
    m = lgb.Booster(model_file=str(out / "cond.txt"))
    ic = json.loads((out / "cond_calibration.json").read_text())
    grid = cfg["conditioned_grid_h"]
    feats = FEATURES + ["h_eff", "h_frac"]
    Fc = []
    for h in grid + [None]:
        he = hl if h is None else np.minimum(h, hl)
        x = df[FEATURES].assign(h_eff=he, h_frac=he / np.maximum(hl, 1e-9))
        Fc.append(np.interp(m.predict(x[feats]), ic["x"], ic["y"]))
    Fc = np.maximum.accumulate(np.column_stack(Fc), axis=1)
    for j, h in enumerate(grid):
        res[f"condg_F_{h}"] = Fc[:, j]
    res["condg_F_renewal"] = Fc[:, -1]
    # hazard on the same grid + renewal
    mh = lgb.Booster(model_file=str(out / "hazard.txt"))
    pts = np.array(sorted(set(grid) | set(H)) + [1e9], float)
    Fh = hazard_cdf(mh, df, cfg, pts)
    for j, h in enumerate(pts[:-1]):
        res[f"hazg_F_{int(h)}"] = Fh[:, j]
    res["hazg_F_renewal"] = Fh[:, -1]
    # demand quantiles
    for k in KINDS:
        for nm in names:
            for a in cfg["quantiles"]:
                res[f"qsep_{k}_{nm}_{a}"] = lgb.Booster(model_file=str(out / f"qsep_{k}_{nm}_{a}.txt")).predict(df[FEATURES])
                res[f"latent_{k}_{nm}_{a}"] = lgb.Booster(model_file=str(out / f"latent_{k}_{nm}_{a}.txt")).predict(df[FEATURES])
        for a in cfg["quantiles"]:
            mq = lgb.Booster(model_file=str(out / f"qcond_{k}_{a}.txt"))
            for h, nm in zip(H + [None], names):
                he = hl if h is None else np.minimum(h, hl)
                x = df[FEATURES].assign(h_eff=he, h_frac=he / np.maximum(hl, 1e-9))
                res[f"qcond_{k}_{nm}_{a}"] = mq.predict(x[FEATURES + ["h_eff", "h_frac"]])
        # no crossing between quantiles, non-decreasing over horizons
        for fam in ("qsep", "qcond", "latent"):
            Q = np.stack([np.column_stack([res[f"{fam}_{k}_{nm}_{a}"] for a in cfg["quantiles"]]) for nm in names], axis=1)
            Q = np.sort(np.clip(Q, 0, None), axis=2)           # rows x horizons x quantiles
            Q = np.maximum.accumulate(Q, axis=1)
            for i, nm in enumerate(names):
                for j, a in enumerate(cfg["quantiles"]):
                    res[f"{fam}_{k}_{nm}_{a}"] = Q[:, i, j].astype("float32")
    return res


def train_all(name: str) -> dict:
    a_reference(name)
    t0 = time.time()
    out = p2_dir(name) / "models"
    out.mkdir(exist_ok=True)
    xy = load_xy(name)
    dpred = pd.read_parquet(p1_dir(name) / "D" / "predictions_dev.parquet", columns=["customer_id", "t", "p_cal"])
    xy = xy.merge(dpred.rename(columns={"p_cal": "p_cal_D"}), on=["customer_id", "t"], how="left", validate="one_to_one")
    log = {"features": FEATURES, "n_features": len(FEATURES)}
    log["classification"] = train_classifiers(name, xy, out)
    print("classifiers", log["classification"], flush=True)
    log["quantile"] = train_quantiles(name, xy, out)
    print("quantile seconds", {k: v for k, v in log["quantile"].items() if k.endswith("seconds")}, flush=True)
    t1 = time.time()
    keep = xy.p1_role.isin(["validation", "cal_fit"]) & xy.label_mature
    pred = predict_all(name, xy[keep].reset_index(drop=True), out)
    pred.to_parquet(p2_dir(name) / "predictions.parquet", index=False)
    log["predict_seconds"] = round(time.time() - t1)
    log["seconds_total"] = round(time.time() - t0)
    log["peak_mb_process"] = round(peak_mb())
    (p2_dir(name) / "train_log.json").write_text(json.dumps(log, indent=2))
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--step", choices=["targets", "train"], required=True)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.step == "targets":
        print(json.dumps(build_targets(args.name), indent=2))
    else:
        print(json.dumps({k: v for k, v in train_all(args.name).items() if k != "features"}, indent=2, default=str))


if __name__ == "__main__":
    main()

"""P2 evaluation: direct multi-horizon models vs the corrected recency Monte Carlo, same rows.

    uv run python -m takfi.evaluation.p2_eval --name n10000

Rows: the 2,000 weighted validation snapshots of the Monte Carlo reference, restricted to mature
labels (1,934): every method on exactly the same rows. Truth: the first OBSERVED exhaustion
(deployable target, T_obs); the behavioural simulation (btruth) is reported next to it to link to
the earlier figures. Exhausting snapshots for which a method says "no exhaustion" stay in every
date metric (their error = time left), and their share is reported.
Direct models: the date comes from the horizon probability curve (piecewise linear between the
model's horizons, 0 at t, P(before renewal) at renewal): P10/P50/P90 of the time to exhaustion,
"no exhaustion" when the curve stays below the level. Interval margins (CQR by predicted
probability group, target 80%) and the display rule (largest tau with median error of shown dates
<= 24 h) are fitted on cal_fit, never on these rows. Monte Carlo keeps its stored margins and tau.
Choice between direct variants: full validation (mature, eligible), rule fixed in configs/p2.yaml.
No independent confirmation set remains (the P1 confirmation half is spent): stated, not hidden.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from takfi.evaluation.forecast_eval import CAL_BINS, COVER_TARGET, DATE_ERROR_MAX_H, TAU_GRID, _wmean, _wquantile
from takfi.generator.run import OUTPUT_DIR
from takfi.models.p1 import load_p1, load_p1_table, peak_mb
from takfi.models.p2 import KINDS, hz_names, load_p2, p2_dir

ALPHA = 0.2                                   # interval score of the P10-P90 band
DIRECT = ("sep", "cond", "haz")
MC = ("recency", "hybrid_R", "hybrid_7d")
HL_BINS = [0, 48, 168, 336, np.inf]
HL_LABELS = ["< 2 days", "2-7 days", "7-14 days", "> 14 days"]


# ------------------------------------------------------------------ dates from a horizon curve
def curve(pred: pd.DataFrame, m: str, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Knots (hours) and F values of a direct model, per row."""
    if m == "sep":
        pts, cols = cfg["horizons_h"], [f"sep_F_{h}h" for h in cfg["horizons_h"]]
    elif m == "cond":
        pts, cols = cfg["conditioned_grid_h"], [f"condg_F_{h}" for h in cfg["conditioned_grid_h"]]
    else:
        pts = sorted(set(cfg["conditioned_grid_h"]) | set(cfg["horizons_h"]))
        cols = [f"hazg_F_{h}" for h in pts]
    pref = {"sep": "sep_F", "cond": "condg_F", "haz": "hazg_F"}[m]
    hl = pred.hours_left.to_numpy(float)[:, None]
    K = np.hstack([np.zeros_like(hl), np.minimum(np.array(pts, float)[None, :], hl), hl])
    V = np.hstack([np.zeros_like(hl), pred[cols].to_numpy(float), pred[[f"{pref}_renewal"]].to_numpy(float)])
    return K, np.maximum.accumulate(V, axis=1)


def curve_quantile(K: np.ndarray, V: np.ndarray, q: float) -> np.ndarray:
    """First time the curve reaches q (linear inside a step); time left (= no exhaustion) if never."""
    reach = V >= q
    j = np.where(reach.any(axis=1), reach.argmax(axis=1), -1)
    out = K[:, -1].copy()
    ok = j > 0
    r = np.flatnonzero(ok)
    jj = j[ok]
    v0, v1, k0, k1 = V[r, jj - 1], V[r, jj], K[r, jj - 1], K[r, jj]
    out[r] = k0 + (q - v0) / np.maximum(v1 - v0, 1e-12) * (k1 - k0)
    out[j == 0] = 0.0
    return out


def add_direct_dates(pred: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = {}
    names = hz_names(cfg)
    for m in DIRECT:
        K, V = curve(pred, m, cfg)
        out[f"{m}_p"] = V[:, -1]
        for q in (10, 50, 90):
            out[f"{m}_h{q}"] = curve_quantile(K, V, q / 100)
        if m == "sep":  # sep_F_* already are its horizon probabilities
            continue
        pts = cfg["conditioned_grid_h"] if m == "cond" else sorted(set(cfg["conditioned_grid_h"]) | set(cfg["horizons_h"]))
        for nm, h in zip(names, cfg["horizons_h"] + [None]):  # every horizon is a knot of the curve
            out[f"{m}_F_{nm}"] = V[:, -1] if h is None else V[:, 1 + pts.index(h)]
    return pd.concat([pred, pd.DataFrame(out, index=pred.index)], axis=1)


# ------------------------------------------------------------------ calibration (cal_fit only)
def truth_y(d: pd.DataFrame, col: str = "T_obs") -> tuple[np.ndarray, np.ndarray]:
    hl = d.hours_left.to_numpy(float)
    T = d[col].to_numpy(float)
    te = np.isfinite(T) & (T < hl)
    return np.clip(np.where(te, T, hl), 0, hl), te


def raw_band(d, m):
    hl = d.hours_left.to_numpy(float)
    lo, mid, hi = (np.clip(np.nan_to_num(d[f"{m}_h{q}"].to_numpy(float), nan=np.inf, posinf=np.inf), 0, hl) for q in (10, 50, 90))
    return hl, lo, mid, hi


def cal_band(d, m, margins):
    hl, lo, mid, hi = raw_band(d, m)
    if margins is None:
        return hl, lo, mid, hi
    grp = np.digitize(d[f"{m}_p"].to_numpy(float), CAL_BINS[1:-1])
    mt = np.asarray(margins)[grp]
    lo, hi = np.clip(lo - mt * hl, 0, hl), np.clip(hi + mt * hl, 0, hl)
    return hl, np.minimum(lo, hi), mid, hi


def fit_margins(d, m, w=None) -> list:
    hl, lo, _, hi = raw_band(d, m)
    y, _ = truth_y(d)
    st = np.maximum(lo - y, y - hi) / hl
    w = np.ones(len(d)) if w is None else w
    grp = np.digitize(d[f"{m}_p"].to_numpy(float), CAL_BINS[1:-1])
    return [(_wquantile(st[grp == k], w[grp == k], COVER_TARGET) if (grp == k).sum() >= 30 else 0.0) for k in range(len(CAL_BINS) - 1)]


def fit_tau(d, m, margins) -> float:
    hl, lo, mid, hi = cal_band(d, m, margins)
    y, _ = truth_y(d)
    said, rel, w = mid < hl, (hi - lo) / hl, np.ones(len(d))
    ok = [tau for tau in TAU_GRID if (said & (rel <= tau)).any()
          and _wquantile(np.abs(mid - y)[said & (rel <= tau)], w[said & (rel <= tau)], 0.5) <= DATE_ERROR_MAX_H]
    return float(max(ok)) if ok else 0.0


# ------------------------------------------------------------------ metrics as functions of row weights
def _ece(p, y, w):
    b = np.minimum((p * 10).astype(int), 9)
    tot = w.sum()
    return float(sum(abs((w[b == k] * (p[b == k] - y[b == k])).sum()) for k in range(10)) / tot) if tot > 0 else np.nan


def date_fns(d: pd.DataFrame, m: str, margins, tau: float, cfg: dict, truth: str = "T_obs") -> dict:
    hl, lo, mid, hi = cal_band(d, m, margins)
    _, rlo, _, rhi = raw_band(d, m)
    y, te = truth_y(d, truth)
    err, width = np.abs(mid - y), hi - lo
    isc = width + 2 / ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    cover, rcover = (lo <= y) & (y <= hi), (rlo <= y) & (y <= rhi)
    said = mid < hl
    shown = said & (width / hl <= tau)
    M = lambda x, s=None: (lambda w: _wmean(x if s is None else x[s], w if s is None else w[s]))
    Q = lambda x, s: (lambda w: _wquantile(x[s], w[s], 0.5) if s.any() and w[s].sum() > 0 else np.nan)
    f = {"date_mae_h_exhausting": M(err, te), "date_median_abs_err_h_exhausting": Q(err, te),
         **{f"within_{k}h_exhausting": M(err <= k, te) for k in (6, 12, 24, 48)},
         "says_no_exhaustion_when_exhausting": M(~said, te), "gives_date_when_no_exhaustion": M(said, ~te),
         "interval_score_all": M(isc), "interval_score_exhausting": M(isc, te),
         "coverage_raw_exhausting": M(rcover, te), "coverage_cal_exhausting": M(cover, te), "coverage_cal_all": M(cover),
         "width_h_median_raw_exhausting": Q(rhi - rlo, te), "width_h_median_cal_exhausting": Q(width, te),
         "shown_share_all": M(shown), "shown_share_exhausting": M(shown, te), "shown_median_abs_err_h": Q(err, shown),
         "shown_mae_h": M(err, shown)}
    if truth == "T_obs":
        names = hz_names(cfg)
        for nm in names:
            p, yy = d[f"{m}_F_{nm}"].to_numpy(float), d[f"y_{nm}"].to_numpy(float)
            f[f"brier_{nm}"] = M((p - yy) ** 2)
            f[f"ece_{nm}"] = (lambda p, yy: lambda w: _ece(p, yy, w))(p, yy)
            f[f"ap_{nm}"] = (lambda p, yy: lambda w: float(average_precision_score(yy, p, sample_weight=w)) if yy.any() else np.nan)(p, yy)
        f["brier_mean_horizons"] = (lambda fs: lambda w: float(np.mean([g(w) for g in fs])))([f[f"brier_{nm}"] for nm in names])
    return f


def pinball(y, qs, alphas):
    return np.mean([np.maximum(a * (y - q), (a - 1) * (y - q)) for q, a in zip(qs, alphas)], axis=0)


def demand_fns(d: pd.DataFrame, fam: str, cfg: dict, kinds=KINDS, names=None) -> dict:
    """fam = Monte Carlo variant or direct family; truth = observed (ok windows) and hidden (all)."""
    A = cfg["quantiles"]
    f = {}
    for k in kinds:
        for nm in names or hz_names(cfg):
            qs = [d[f"{fam}_{k}_{nm}_{a}"].to_numpy(float) for a in A]
            for tr, y, s in (("obs", d[f"cum_{k}_{nm}"].to_numpy(float), (d[f"status_{k}_{nm}"] == "ok").to_numpy()),
                             ("true", d[f"true_{k}_{nm}"].to_numpy(float), np.ones(len(d), bool))):
                y0 = np.nan_to_num(y)
                pb, cv = pinball(y0, qs, A), (qs[0] <= y0) & (y0 <= qs[-1])
                f[f"pinball_{tr}_{k}_{nm}"] = (lambda x, s: lambda w: _wmean(x[s], w[s]))(pb, s)
                f[f"coverage_{tr}_{k}_{nm}"] = (lambda x, s: lambda w: _wmean(x[s], w[s]))(cv, s)
        f[f"pinball_true_mean_renewal"] = None
    f.pop("pinball_true_mean_renewal")
    if "renewal" in (names or hz_names(cfg)) and len(kinds) == 2:
        g, s = f["pinball_true_general_renewal"], f["pinball_true_social_renewal"]
        f["pinball_true_mean_renewal"] = lambda w: (g(w) + s(w)) / 2
        go, so = f["pinball_obs_general_renewal"], f["pinball_obs_social_renewal"]
        f["pinball_obs_mean_renewal"] = lambda w: (go(w) + so(w)) / 2
        cg, cs = f["coverage_true_general_renewal"], f["coverage_true_social_renewal"]
        f["coverage_true_mean_renewal"] = lambda w: (cg(w) + cs(w)) / 2
    return f


def shortage_fns(d: pd.DataFrame, m: str) -> dict:
    yd = d.btruth_deficit.to_numpy(float)
    dl, dm, dh = (d[f"{m}_def{q}"].to_numpy(float) for q in (10, 50, 90))
    short = yd > 0
    return {"shortage_mae_mb_when_short": lambda w: _wmean(np.abs(dm - yd)[short], w[short]),
            "shortage_mae_mb_all": lambda w: _wmean(np.abs(dm - yd), w),
            "shortage_pinball_p50": lambda w: _wmean(0.5 * np.abs(yd - dm), w),
            "shortage_coverage_raw_when_short": lambda w: _wmean(((dl <= yd) & (yd <= dh))[short], w[short]),
            "shortage_said_when_short": lambda w: _wmean((dm > 0)[short], w[short]),
            "shortage_said_when_none": lambda w: _wmean((dm > 0)[~short], w[~short])}


class Boot:
    """Paired customer bootstrap: the same multinomial customer weights for every method."""

    def __init__(self, d: pd.DataFrame, B: int, seed: int, weighted: bool = True):
        cust = d.customer_id.unique()
        self.ci = d.customer_id.map({c: i for i, c in enumerate(cust)}).to_numpy()
        self.W = np.random.default_rng(seed).multinomial(len(cust), np.full(len(cust), 1 / len(cust)), size=B).astype(float)
        self.w0 = d.weight.to_numpy(float) if weighted else np.ones(len(d))

    def run(self, fns: dict) -> tuple[dict, dict]:
        point = {k: fn(self.w0) for k, fn in fns.items()}
        samples = {k: np.array([fn(self.w0 * self.W[b, self.ci]) for b in range(len(self.W))]) for k, fn in fns.items()}
        return point, samples


def summarize(point: dict, samples: dict) -> dict:
    return {k: {"value": _r(v), "ci95": [_r(np.nanquantile(samples[k], 0.025)), _r(np.nanquantile(samples[k], 0.975))]}
            for k, v in point.items()}


def diff(sa: dict, sb: dict, pa: dict, pb: dict) -> dict:
    out = {}
    for k in sa:
        if k in sb:
            x = sa[k] - sb[k]
            out[k] = {"value": _r(pa[k] - pb[k]), "ci95": [_r(np.nanquantile(x, 0.025)), _r(np.nanquantile(x, 0.975))],
                      "relative": _r((pa[k] - pb[k]) / pb[k]) if pb[k] not in (0, None) and np.isfinite(pb[k]) else None}
    return out


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 5)


def _sig(dd: dict, k: str) -> int:
    """-1 = significantly lower, +1 = significantly higher, 0 = CI includes 0."""
    lo, hi = dd[k]["ci95"]
    return -1 if hi is not None and hi < 0 else (1 if lo is not None and lo > 0 else 0)


# ------------------------------------------------------------------ main
def run(name: str) -> dict:
    t0 = time.time()
    cfg = load_p2()
    p1cfg = load_p1()
    names = hz_names(cfg)
    B, bseed = cfg["bootstrap"]["resamples"], cfg["bootstrap"]["seed"]
    tg = pd.read_parquet(p2_dir(name) / "targets.parquet")
    pred = pd.read_parquet(p2_dir(name) / "predictions.parquet")
    tab = load_p1_table(name, ["customer_id", "t", "role", "p1_role", "label_mature", "eligible_at_t", "hours_left", "scenario",
                               "cv", "tenure_at_start", "history_days_full"])
    pred = pred.merge(tab.drop(columns=["role"]), on=["customer_id", "t"], how="left", validate="one_to_one")
    pred = pred.merge(tg.drop(columns=["hours_left"]), on=["customer_id", "t"], how="left", validate="one_to_one")
    pred = pred[pred.eligible_at_t & pred.label_mature].reset_index(drop=True)
    pred = add_direct_dates(pred, cfg)
    cal, val = pred[pred.p1_role == "cal_fit"], pred[pred.p1_role == "validation"].assign(weight=1.0)

    # calibration of the direct models on cal_fit (never on the evaluation rows)
    margins = {m: fit_margins(cal, m) for m in DIRECT}
    taus = {m: fit_tau(cal, m, margins[m]) for m in DIRECT}
    sel = json.loads((OUTPUT_DIR / name / "model" / "forecast_selection.json").read_text())
    for v in MC:  # the reference's margins and tau (fitted earlier on the select stage), also for the variants
        margins[v], taus[v] = sel["calibration"]["btruth"]["recency"]["time"], sel["low_conf_tau"]["btruth"]
    res = {"calibration_direct_on_cal_fit": {m: {"time_margins": margins[m], "tau": taus[m]} for m in DIRECT},
           "calibration_mc": {"time_margins": margins["recency"], "tau": taus["recency"],
                              "note": "stored reference margins; the rescaled variants borrow them"}}

    # variant choice on the full validation (unweighted, one row per snapshot)
    bv = Boot(val, 1, bseed, weighted=False)
    full = {m: {k: _r(v) for k, v in bv.run(date_fns(val, m, margins[m], taus[m], cfg))[0].items()} for m in DIRECT}
    rank = pd.DataFrame({m: {"is": full[m]["interval_score_all"], "brier": full[m]["brier_mean_horizons"]} for m in DIRECT}).T.rank()
    mean_rank = rank.mean(axis=1)
    chosen = "sep" if mean_rank["sep"] == mean_rank.min() else str(mean_rank.idxmin())
    qfull = {fam: _r(np.mean([bv.run({k: f})[0][k] for k, f in demand_fns(val, fam, cfg).items()
                              if k.startswith("pinball_obs_") and "mean" not in k])) for fam in ("qsep", "qcond")}
    qchosen = "qsep" if qfull["qsep"] <= qfull["qcond"] else "qcond"
    res["full_validation"] = {"rows": len(val), "customers": int(val.customer_id.nunique()), "date_and_horizons": full,
                              "mean_rank": mean_rank.to_dict(), "chosen_date_model": chosen,
                              "demand_pinball_obs_mean_all_horizons": qfull, "chosen_demand_model": qchosen}

    # censoring per horizon (full validation): window status, and what fitting on ok windows only costs
    cens = {}
    for k in KINDS:
        for nm in names:
            st = val[f"status_{k}_{nm}"]
            y = val[f"true_{k}_{nm}"].to_numpy(float)
            row = {"share": st.value_counts(normalize=True).round(4).to_dict()}
            for fam in ("qsep", "latent"):
                qs = [val[f"{fam}_{k}_{nm}_{a}"].to_numpy(float) for a in cfg["quantiles"]]
                pb = pinball(y, qs, cfg["quantiles"])
                for s in ("ok", "censored", "missing"):
                    msk = (st == s).to_numpy()
                    if msk.any():
                        row[f"{fam}_pinball_true_{s}"] = _r(pb[msk].mean())
                        row[f"{fam}_p50_bias_true_{s}"] = _r((qs[1] - y)[msk].mean())
                        row[f"{fam}_coverage_true_{s}"] = _r(((qs[0] <= y) & (y <= qs[2]))[msk].mean())
                row[f"{fam}_pinball_true_all"] = _r(pb.mean())
            cens[f"{k}_{nm}"] = row
    res["censoring_full_validation"] = cens

    # ---------------------------------------------------------- reference rows (same rows for all)
    ref = pd.read_parquet(OUTPUT_DIR / name / "model" / "forecast_validation_rows.parquet",
                          columns=["customer_id", "t", "weight", "hours_left", "btruth_exhaust_h", "btruth_deficit", "btruth_demand",
                                   "recency_h50", "recency_p"])
    mcr = pd.read_parquet(p2_dir(name) / "mc_rows.parquet")
    mc_info = json.loads((p2_dir(name) / "mc_info.json").read_text())
    d = ref.drop(columns=["recency_h50", "recency_p"]).merge(mcr, on=["customer_id", "t"], how="left", validate="one_to_one")
    d = d.merge(pred.drop(columns=["hours_left"]), on=["customer_id", "t"], how="inner", validate="one_to_one")
    d = d[d.ok.fillna(False).astype(bool)].reset_index(drop=True)
    res["reference_rows"] = {"rows": len(d), "customers": int(d.customer_id.nunique()), "of": len(ref),
                             "dropped": "immature labels (66) and rows without a simulation", "mc_rerun": mc_info}
    methods = list(MC) + list(DIRECT)
    boot = Boot(d, B, bseed)
    P, S = {}, {}
    for m in methods:
        P[m], S[m] = boot.run(date_fns(d, m, margins[m], taus[m], cfg))
    res["dates_and_horizons"] = {m: summarize(P[m], S[m]) for m in methods}
    res["dates_vs_recency"] = {m: diff(S[m], S["recency"], P[m], P["recency"]) for m in methods if m != "recency"}
    # link to the earlier figures: behavioural simulation truth
    bt = {m: boot.run(date_fns(d, m, margins[m], taus[m], cfg, truth="btruth_exhaust_h")) for m in ("recency", chosen)}
    res["dates_vs_btruth"] = {m: summarize(*bt[m]) for m in bt}
    res["dates_vs_btruth_diff"] = diff(bt[chosen][1], bt["recency"][1], bt[chosen][0], bt["recency"][0])

    # demand per kind and horizon
    DP, DS = {}, {}
    for fam in ("recency", "hybrid_R", "hybrid_7d", "qsep", "qcond", "latent"):
        DP[fam], DS[fam] = boot.run(demand_fns(d, fam, cfg))
    res["demand"] = {fam: summarize(DP[fam], DS[fam]) for fam in DP}
    res["demand_vs_recency"] = {fam: diff(DS[fam], DS["recency"], DP[fam], DP["recency"]) for fam in DP if fam != "recency"}
    res["demand_note"] = "latent = trained on the hidden demand: diagnostic only, not deployable"

    # shortage (simulation): Monte Carlo variants only (the direct models do not give a shortage)
    SP, SS = {}, {}
    for m in MC:
        SP[m], SS[m] = boot.run(shortage_fns(d, m))
    res["shortage"] = {m: summarize(SP[m], SS[m]) for m in MC}
    res["shortage_vs_recency"] = {m: diff(SS[m], SS["recency"], SP[m], SP["recency"]) for m in MC if m != "recency"}

    # breakdowns: time left to renewal and segments (point values, paired MAE / IS difference vs recency)
    segs = {"all": np.ones(len(d), bool)}
    hlb = pd.cut(d.hours_left, HL_BINS, labels=HL_LABELS, right=False)
    for lab in HL_LABELS:
        segs[f"time left {lab}"] = (hlb == lab).to_numpy()
    segs |= {"Monte Carlo own-history rows (the earlier 48.8 h figure)": (d.src == "own").to_numpy(),
             "Monte Carlo cold start (donors)": (d.src == "donors").to_numpy(),
             "short own history (< 3 full days in 28)": (d.history_days_full < 3).to_numpy(),
             "cold start (tenure < 60 days at start)": (d.tenure_at_start < 60).to_numpy(),
             "sudden change scenarios": d.scenario.isin(p1cfg["sudden_change_scenarios"]).to_numpy(),
             "high volatility (cv >= 0.6)": (d.cv >= 0.6).to_numpy()}
    keys = ["date_mae_h_exhausting", "date_median_abs_err_h_exhausting", "within_24h_exhausting", "interval_score_all",
            "coverage_cal_exhausting", "shown_share_all", "shown_median_abs_err_h", "brier_renewal", "brier_24h"]
    bd = {}
    for sname, msk in segs.items():
        ds = d[msk].reset_index(drop=True)
        if len(ds) < 20:
            continue
        _, te = truth_y(ds)
        bs = Boot(ds, 200, bseed)
        entry = {"rows": len(ds), "exhausting_rows": int(te.sum()), "customers": int(ds.customer_id.nunique())}
        pp, ss = {}, {}
        for m in ("recency", "hybrid_R", chosen) + tuple(x for x in DIRECT if x != chosen):
            fns = {k: v for k, v in date_fns(ds, m, margins[m], taus[m], cfg).items() if k in keys}
            pp[m], ss[m] = bs.run(fns)
            entry[m] = {k: _r(v) for k, v in pp[m].items()}
        entry[f"{chosen}-recency"] = diff(ss[chosen], ss["recency"], pp[chosen], pp["recency"])
        entry["hybrid_R-recency"] = diff(ss["hybrid_R"], ss["recency"], pp["hybrid_R"], pp["recency"])
        dfn = {k: v for k, v in demand_fns(ds, "recency", cfg, names=["renewal"]).items() if k == "pinball_true_mean_renewal"}
        qfn = {k: v for k, v in demand_fns(ds, qchosen, cfg, names=["renewal"]).items() if k == "pinball_true_mean_renewal"}
        a, b = bs.run(qfn), bs.run(dfn)
        entry[f"demand_pinball_true_renewal_{qchosen}-recency"] = diff(a[1], b[1], a[0], b[0])
        bd[sname] = entry
    res["breakdown"] = bd

    # ---------------------------------------------------------- acceptance (configs/p2.yaml, locked before results)
    acc = cfg["acceptance"]
    dd = res["dates_vs_recency"][chosen]
    rc, ch = res["dates_and_horizons"]["recency"], res["dates_and_horizons"][chosen]
    lo_c, hi_c = acc["date"]["coverage_exhausting_range"]
    date_ok = {"mae_reduction>=10%_and_significant": (dd["date_mae_h_exhausting"]["relative"] or 0) <= -acc["date"]["mae_exhausting_reduction_min"]
               and _sig(dd, "date_mae_h_exhausting") == -1,
               "interval_score_better_significant": _sig(dd, "interval_score_all") == -1,
               "coverage_exhausting_in_range": lo_c <= ch["coverage_cal_exhausting"]["value"] <= hi_c,
               "width_not_wider": ch["width_h_median_cal_exhausting"]["value"] <= rc["width_h_median_cal_exhausting"]["value"],
               "shown_share_not_lower": ch["shown_share_all"]["value"] >= rc["shown_share_all"]["value"]}
    better = sum(_sig(dd, f"brier_{nm}") == -1 for nm in names)
    worse = sum(_sig(dd, f"brier_{nm}") == 1 for nm in names)
    hz_ok = {"brier_better_horizons": better, "brier_worse_horizons": worse,
             "pass": better >= acc["horizons"]["brier_better_min_horizons"] and worse <= acc["horizons"]["brier_worse_max_horizons"]}
    qd = res["demand_vs_recency"][qchosen]
    qv = res["demand"][qchosen]
    lo_d, hi_d = acc["demand"]["coverage_range"]
    dem_ok = {"pinball_reduction>=5%_and_significant": (qd["pinball_true_mean_renewal"]["relative"] or 0) <= -acc["demand"]["pinball_reduction_min"]
              and _sig(qd, "pinball_true_mean_renewal") == -1,
              "coverage_in_range": lo_d <= qv["coverage_true_mean_renewal"]["value"] <= hi_d}
    hyb = {}
    for v in ("hybrid_R", "hybrid_7d"):
        dv, sv = res["dates_vs_recency"][v], res["shortage_vs_recency"][v]
        hyb[v] = {"date_mae_or_interval_score_better": _sig(dv, "date_mae_h_exhausting") == -1 or _sig(dv, "interval_score_all") == -1,
                  "shortage_mae_not_worse": _sig(sv, "shortage_mae_mb_when_short") != 1}
        hyb[v]["pass"] = all(hyb[v].values())
    res["acceptance"] = {"date": date_ok | {"pass": all(date_ok.values()), "model": chosen},
                         "horizons": hz_ok | {"model": chosen},
                         "demand": dem_ok | {"pass": all(dem_ok.values()), "model": qchosen},
                         "hybrid_mc": hyb,
                         "independent_confirmation": "none: the P1 confirmation half is spent; P2 choices and the "
                                                     "comparison are both on validation"}
    res["seconds"] = round(time.time() - t0)
    res["peak_mb"] = round(peak_mb())
    (p2_dir(name) / "eval.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(args.name)
    print(json.dumps({k: r[k] for k in ("reference_rows", "acceptance", "seconds", "peak_mb")}, indent=2, default=str))


if __name__ == "__main__":
    main()

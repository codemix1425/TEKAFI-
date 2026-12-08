"""P2.1 evaluation: censoring-aware demand (qimp) and its hybrid, against the P2 candidates.

    uv run python -m takfi.evaluation.p21_eval --name n10000

A. Direct demand models (qsep, qimp; latent = diagnostic only) on the full validation (mature,
   eligible): pinball, MAE and bias of P50, coverage, width and interval score of P10-P90, per kind
   and horizon, against the hidden demand (synthetic evaluation) and the observed ok windows; by
   window status (ok / censored / missing, P2 definitions), high usage, cold start, time left.
B. Monte Carlo rows (1,930 mature reference rows, weighted): recency, hybrid_7d, hybrid_impR
   (primary), hybrid_imp7d (reported only), with qsep / qimp / latent next to them: demand,
   shortage, dates, Brier; dependence checks of the rescaled paths.
C. Date display: sep's date when it passes its confidence rule (P2, tau from cal_fit), and the
   consistency rule fixed in configs/p21.yaml; shown share and accuracy with both denominators.
Acceptance: configs/p21.yaml (locked in p21/criteria_lock.json before any result).
Validation has been used for every P2 / P2.1 choice: it is NOT an independent confirmation.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from takfi.evaluation.forecast_eval import _wmean, _wquantile
from takfi.evaluation.p2_eval import (Boot, _r, _sig, add_direct_dates, cal_band, date_fns, diff, pinball, summarize,
                                      truth_y)
from takfi.generator.run import OUTPUT_DIR
from takfi.models.p1 import load_p1_table, peak_mb
from takfi.models.p2 import KINDS, hz_names, load_p2, p2_dir
from takfi.models.p21 import load_p21, p21_dir

HL_BINS = [0, 48, 168, 336, np.inf]
HL_LABELS = ["< 2 days", "2-7 days", "7-14 days", "> 14 days"]


def demand_fns(d: pd.DataFrame, fam: str, k: str, nm: str, A: list, alpha: float, truth: str = "true",
               mask: np.ndarray | None = None) -> dict:
    """Metrics of one family / kind / horizon as functions of row weights."""
    if truth == "true":
        y, s = d[f"true_{k}_{nm}"].to_numpy(float), np.ones(len(d), bool)
    else:
        y, s = d[f"cum_{k}_{nm}"].to_numpy(float), (d[f"status_{k}_{nm}"] == "ok").to_numpy()
    if mask is not None:
        s = s & mask
    y = np.nan_to_num(y)
    lo, mid, hi = (d[f"{fam}_{k}_{nm}_{a}"].to_numpy(float) for a in A)
    pb = pinball(y, (lo, mid, hi), A)
    isc = (hi - lo) + 2 / alpha * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    M = lambda x: (lambda w: _wmean(x[s], w[s]))
    return {"pinball": M(pb), "p50_mae": M(np.abs(mid - y)), "p50_bias": M(mid - y), "coverage": M((lo <= y) & (y <= hi)),
            "interval_score": M(isc), "width_median": lambda w: _wquantile((hi - lo)[s], w[s], 0.5) if s.any() else np.nan}


def mean_kinds(fns_by_kind: dict, key: str):
    return lambda w: float(np.mean([f[key](w) for f in fns_by_kind.values()]))


def compare_demand(d: pd.DataFrame, fams: list, boot: Boot, cfg: dict, names: list, alpha: float, mask=None,
                   truths=("true", "obs"), ci_keys=("pinball", "p50_bias", "coverage", "interval_score", "p50_mae")) -> dict:
    A = cfg["quantiles"]
    res, S, P = {}, {}, {}
    for fam in fams:
        fns = {}
        for tr in truths:
            for nm in names:
                per = {k: demand_fns(d, fam, k, nm, A, alpha, tr, mask) for k in KINDS}
                for k in KINDS:
                    for key, f in per[k].items():
                        if key in ci_keys:
                            fns[f"{tr}_{k}_{nm}_{key}"] = f
                for key in ci_keys:
                    fns[f"{tr}_mean_{nm}_{key}"] = mean_kinds(per, key)
                for k in KINDS:   # width: point value only (weighted median, no bootstrap)
                    res.setdefault(fam, {})[f"{tr}_{k}_{nm}_width_median"] = _r(per[k]["width_median"](boot.w0))
        P[fam], S[fam] = boot.run(fns)
        res.setdefault(fam, {}).update(summarize(P[fam], S[fam]))
    return res, P, S


def run(name: str) -> dict:
    t0 = time.time()
    cfg, cfg2 = load_p21(), load_p2()
    names = hz_names(cfg2)
    B, bseed = cfg["evaluation"]["bootstrap"]["resamples"], cfg["evaluation"]["bootstrap"]["seed"]
    alpha = cfg["evaluation"]["interval_alpha"]
    pred = pd.read_parquet(p2_dir(name) / "predictions.parquet")
    pred = pred.merge(pd.read_parquet(p21_dir(name) / "predictions.parquet"), on=["customer_id", "t"], validate="one_to_one")
    tab = load_p1_table(name, ["customer_id", "t", "role", "p1_role", "label_mature", "eligible_at_t", "hours_left",
                               "history_days_full", "general_avg_14d_mb", "social_avg_14d_mb"]).drop(columns="role")
    tg = pd.read_parquet(p2_dir(name) / "targets.parquet").drop(columns=["hours_left"])
    ti = pd.read_parquet(p21_dir(name) / "targets.parquet", columns=["customer_id", "t"] + [f"imp_share_{k}_renewal" for k in KINDS])
    pred = pred.merge(tab, on=["customer_id", "t"], how="left").merge(tg, on=["customer_id", "t"], how="left").merge(ti, on=["customer_id", "t"], how="left")
    pred = pred[pred.eligible_at_t & pred.label_mature].reset_index(drop=True)
    val = pred[pred.p1_role == "validation"].reset_index(drop=True).assign(weight=1.0)
    res = {"rows_full_validation": len(val), "customers": int(val.customer_id.nunique()),
           "validation_note": "used for every P2 / P2.1 choice: not an independent confirmation"}

    # ---------------------------------------------------------- A. direct demand, full validation
    fams = ["qsep", "qimp", "latent"]
    bv = Boot(val, B, bseed, weighted=False)
    A_res, A_P, A_S = compare_demand(val, fams, bv, cfg, names, alpha)
    res["A_direct_demand"] = A_res
    res["A_qimp_minus_qsep"] = diff(A_S["qimp"], A_S["qsep"], A_P["qimp"], A_P["qsep"])
    res["A_note"] = "latent = trained on the hidden demand: diagnostic reference only"
    # by window status at renewal (P2 statuses), high usage, cold start, time left
    use = val.general_avg_14d_mb.fillna(0) + val.social_avg_14d_mb.fillna(0)
    hlb = pd.cut(val.hours_left, HL_BINS, labels=HL_LABELS, right=False)
    segs = {}
    for st in ("ok", "censored", "missing"):
        segs[f"renewal window {st} (general)"] = (val.status_general_renewal == st).to_numpy()
    segs["high usage (top quartile, 14-day average)"] = (use >= use.quantile(0.75)).to_numpy()
    segs["cold start (< 3 full days in 28)"] = (val.history_days_full < 3).to_numpy()
    for lab in HL_LABELS:
        segs[f"time left {lab}"] = (hlb == lab).to_numpy()
    seg_out = {}
    for sname, m in segs.items():
        ds = val[m].reset_index(drop=True)
        bs = Boot(ds, 200, bseed, weighted=False)
        r_, p_, s_ = compare_demand(ds, fams, bs, cfg, ["renewal", "168h"], alpha, truths=("true",),
                                    ci_keys=("pinball", "p50_bias", "coverage", "interval_score"))
        seg_out[sname] = {"rows": len(ds), "customers": int(ds.customer_id.nunique()),
                          **{f: {k: v["value"] if isinstance(v, dict) else v for k, v in r_[f].items()} for f in fams},
                          "qimp-qsep": {k: v for k, v in diff(s_["qimp"], s_["qsep"], p_["qimp"], p_["qsep"]).items()
                                        if k.startswith("true_mean_")}}
    res["A_segments"] = seg_out

    # ---------------------------------------------------------- B. Monte Carlo rows
    ref = pd.read_parquet(OUTPUT_DIR / name / "model" / "forecast_validation_rows.parquet",
                          columns=["customer_id", "t", "weight", "hours_left", "btruth_exhaust_h", "btruth_deficit"])
    mcr = pd.read_parquet(p21_dir(name) / "mc_rows.parquet")
    d = ref.merge(mcr, on=["customer_id", "t"], how="left", validate="one_to_one")
    d = d.merge(pred.drop(columns=["hours_left"]), on=["customer_id", "t"], how="inner", validate="one_to_one")
    d = d[d.ok.fillna(False).astype(bool)].reset_index(drop=True)
    d = add_direct_dates(d, cfg2)
    res["B_rows"] = {"rows": len(d), "customers": int(d.customer_id.nunique()),
                     "mc_rerun": json.loads((p21_dir(name) / "mc_info.json").read_text())}
    boot = Boot(d, B, bseed)
    mcv = ["recency", "hybrid_7d", "hybrid_impR", "hybrid_imp7d"]
    B_res, B_P, B_S = compare_demand(d, mcv + fams, boot, cfg, ["168h", "renewal"], alpha, truths=("true",))
    res["B_demand"] = B_res
    res["B_demand_vs_hybrid_7d"] = {f: diff(B_S[f], B_S["hybrid_7d"], B_P[f], B_P["hybrid_7d"]) for f in mcv + fams if f != "hybrid_7d"}
    # shortage
    yd = d.btruth_deficit.to_numpy(float)
    short = yd > 0

    def sfns(m):
        dl, dm, dh = (d[f"{m}_def{q}"].to_numpy(float) for q in (10, 50, 90))
        isc = (dh - dl) + 2 / alpha * (np.maximum(dl - yd, 0) + np.maximum(yd - dh, 0))
        return {"shortage_mae_mb_when_short": lambda w: _wmean(np.abs(dm - yd)[short], w[short]),
                "shortage_mae_mb_all": lambda w: _wmean(np.abs(dm - yd), w),
                "shortage_bias_mb_all": lambda w: _wmean(dm - yd, w),
                "shortage_pinball_p50": lambda w: _wmean(0.5 * np.abs(yd - dm), w),
                "shortage_coverage_raw": lambda w: _wmean((dl <= yd) & (yd <= dh), w),
                "shortage_coverage_raw_when_short": lambda w: _wmean(((dl <= yd) & (yd <= dh))[short], w[short]),
                "shortage_interval_score": lambda w: _wmean(isc, w)}
    SP, SS = {}, {}
    for m in mcv:
        SP[m], SS[m] = boot.run(sfns(m))
    res["B_shortage"] = {m: summarize(SP[m], SS[m]) for m in mcv}
    res["B_shortage_vs_hybrid_7d"] = {m: diff(SS[m], SS["hybrid_7d"], SP[m], SP["hybrid_7d"]) for m in mcv if m != "hybrid_7d"}
    # dates and Brier (Monte Carlo margins and tau as in P2; sep with its cal_fit margins and tau)
    p2e = json.loads((p2_dir(name) / "eval.json").read_text())
    margins = {m: p2e["calibration_mc"]["time_margins"] for m in mcv} | {"sep": p2e["calibration_direct_on_cal_fit"]["sep"]["time_margins"]}
    taus = {m: p2e["calibration_mc"]["tau"] for m in mcv} | {"sep": p2e["calibration_direct_on_cal_fit"]["sep"]["tau"]}
    DP, DS = {}, {}
    for m in mcv + ["sep"]:
        DP[m], DS[m] = boot.run(date_fns(d, m, margins[m], taus[m], cfg2))
    res["B_dates"] = {m: summarize(DP[m], DS[m]) for m in DP}
    res["B_dates_vs_hybrid_7d"] = {m: diff(DS[m], DS["hybrid_7d"], DP[m], DP["hybrid_7d"]) for m in DP if m != "hybrid_7d"}
    # breakdown of shortage / demand on the MC rows: time left, cold start (donors), high usage
    hlb_d = pd.cut(d.hours_left, HL_BINS, labels=HL_LABELS, right=False)
    use_d = d.general_avg_14d_mb.fillna(0) + d.social_avg_14d_mb.fillna(0)
    bsegs = {f"time left {lab}": (hlb_d == lab).to_numpy() for lab in HL_LABELS}
    bsegs["cold start (donor paths)"] = (d.src == "donors").to_numpy()
    bsegs["high usage (top quartile)"] = (use_d >= use_d.quantile(0.75)).to_numpy()
    bsegs["exhausting (observed)"] = truth_y(d)[1]
    bout = {}
    for sname, m in bsegs.items():
        ds = d[m].reset_index(drop=True)
        if len(ds) < 30:
            continue
        bs = Boot(ds, 200, bseed)
        yd_s = ds.btruth_deficit.to_numpy(float)
        e = {"rows": len(ds)}
        sp, ss = {}, {}
        for v in ("hybrid_7d", "hybrid_impR", "recency"):
            dm = ds[f"{v}_def50"].to_numpy(float)
            fns = {"shortage_mae_mb_all": (lambda dm: lambda w: _wmean(np.abs(dm - yd_s), w))(dm),
                   "shortage_bias_mb_all": (lambda dm: lambda w: _wmean(dm - yd_s, w))(dm)}
            per = {k: demand_fns(ds, v, k, "renewal", cfg["quantiles"], alpha) for k in KINDS}
            fns["demand_pinball_true_renewal"] = mean_kinds(per, "pinball")
            fns["demand_bias_true_renewal"] = mean_kinds(per, "p50_bias")
            sp[v], ss[v] = bs.run(fns)
            e[v] = {k: _r(x) for k, x in sp[v].items()}
        e["hybrid_impR-hybrid_7d"] = diff(ss["hybrid_impR"], ss["hybrid_7d"], sp["hybrid_impR"], sp["hybrid_7d"])
        bout[sname] = e
    res["B_segments"] = bout

    # dependence of the rescaled paths (point values: means over rows; joint and sum calibration)
    dep = {}
    for v in mcv:
        row = {k: _r(np.nanmean(d[f"{v}_{k}"])) for k in ("corr_gs_pearson", "corr_gs_spearman", "corr_7d_rest", "lag1_daily_autocorr")}
        for nm in ("168h", "renewal"):
            yg, ys = d[f"true_general_{nm}"].to_numpy(float), d[f"true_social_{nm}"].to_numpy(float)
            ing = (d[f"{v}_general_{nm}_0.1"] <= yg) & (yg <= d[f"{v}_general_{nm}_0.9"])
            ins = (d[f"{v}_social_{nm}_0.1"] <= ys) & (ys <= d[f"{v}_social_{nm}_0.9"])
            w = d.weight.to_numpy(float)
            ysum = yg + ys
            lo, mid, hi = (d[f"{v}_sum_{nm}_{q}"].to_numpy(float) for q in (0.1, 0.5, 0.9))
            row[nm] = {"joint_inside_observed": _r(_wmean(ing & ins, w)),
                       "joint_inside_predicted_by_paths": _r(_wmean(d[f"{v}_joint_{nm}"], w)),
                       "joint_if_independent (product of observed marginals)": _r(_wmean(ing, w) * _wmean(ins, w)),
                       "sum_coverage_true": _r(_wmean((lo <= ysum) & (ysum <= hi), w)),
                       "sum_pinball_true": _r(_wmean(pinball(ysum, (lo, mid, hi), cfg["quantiles"]), w))}
        dep[v] = row
    res["B_dependence"] = dep
    res["B_dependence_note"] = ("Rescaling multiplies each path's future by one factor per kind: the shape inside a path "
                                "(hour of day, weekday, sudden changes, lag-1 autocorrelation) is unchanged. The general/social rank "
                                "(Spearman) dependence is unchanged exactly when the window is the whole future (hybrid_R / "
                                "hybrid_impR), only approximately with a 7-day window; Pearson and the early/late correlation "
                                "change. Calibration of the joint is checked against the hidden demand.")

    # ---------------------------------------------------------- C. date display
    est = "hybrid_7d"
    hl, lo, mid, hi = cal_band(d, "sep", margins["sep"])
    y, te = truth_y(d)
    yb, teb = truth_y(d, "btruth_exhaust_h")
    w = d.weight.to_numpy(float)
    shown = (mid < hl) & ((hi - lo) / hl <= taus["sep"])
    cons = shown & (d[f"{est}_p"].to_numpy(float) >= 0.5)
    _, _, emid, _ = cal_band(d, est, margins[est])
    disp = {}
    for rule, s in (("sep confidence rule (P2)", shown), ("+ consistency with the shortage estimator", cons)):
        err = np.abs(mid - y)
        disp[rule] = {"shown_rows": int(s.sum()), "shown_share_of_all_snapshots": _r(_wmean(s, w)),
                      "shown_share_of_exhausting": _r(_wmean(s[te], w[te])), "exhausting_rows": int(te.sum()),
                      "median_abs_err_h_shown": _r(_wquantile(err[s], w[s], 0.5)) if s.any() else None,
                      "mae_h_shown": _r(_wmean(err[s], w[s])),
                      "within_24h_of_shown": _r(_wmean((err <= 24)[s], w[s])),
                      "false_dates_share_of_shown (no exhaustion)": _r(_wmean(~te[s], w[s])),
                      "median_abs_err_h_shown_vs_behavioural": _r(_wquantile(np.abs(mid - yb)[s], w[s], 0.5)) if s.any() else None,
                      "shown_with_estimator_p_below_0.5": int((s & (d[f"{est}_p"].to_numpy() < 0.5)).sum()),
                      "shown_where_estimator_says_no_exhaustion": int((s & (emid >= hl)).sum()),
                      "median_abs_gap_h_sep_vs_estimator_date (shown, both dated)": _r(np.median(np.abs(mid - emid)[s & (emid < hl)])) if (s & (emid < hl)).any() else None,
                      "sep_p_at_shown_median": _r(np.median(d.sep_p.to_numpy()[s])) if s.any() else None}
    res["C_date_display"] = disp
    res["C_note"] = "the shown date is sep's P50, so P(exhaustion before renewal) >= 0.5 by construction for sep itself"

    # ---------------------------------------------------------- acceptance (configs/p21.yaml)
    acc = cfg["acceptance"]
    dA = res["A_qimp_minus_qsep"]
    q_imp, q_sep = res["A_direct_demand"]["qimp"], res["A_direct_demand"]["qsep"]
    lo_c, hi_c = acc["demand"]["renewal_coverage_true_range"]
    cens_seg = res["A_segments"]["renewal window censored (general)"]["qimp-qsep"]
    short_ok = all(_sig(dA, f"true_mean_{nm}_pinball") != 1 for nm in ("6h", "12h", "24h", "48h", "72h"))
    a_dem = {"renewal_pinball_true_reduction>=10%_significant":
             (dA["true_mean_renewal_pinball"]["relative"] or 0) <= -acc["demand"]["renewal_pinball_true_reduction_min"]
             and _sig(dA, "true_mean_renewal_pinball") == -1,
             "renewal_coverage_true_in_range": lo_c <= q_imp["true_mean_renewal_coverage"]["value"] <= hi_c,
             "censored_windows_pinball_better_significant": _sig(cens_seg, "true_mean_renewal_pinball") == -1,
             "short_horizons_not_worse": short_ok,
             "renewal_abs_bias_lower": abs(q_imp["true_mean_renewal_p50_bias"]["value"]) < abs(q_sep["true_mean_renewal_p50_bias"]["value"])}
    a_dem["pass"] = all(a_dem.values())
    sv, dv = res["B_shortage_vs_hybrid_7d"]["hybrid_impR"], res["B_dates_vs_hybrid_7d"]["hybrid_impR"]
    a_hyb = {"shortage_pinball_or_mae_better": _sig(sv, "shortage_pinball_p50") == -1 or _sig(sv, "shortage_mae_mb_when_short") == -1,
             "shortage_neither_worse": _sig(sv, "shortage_pinball_p50") != 1 and _sig(sv, "shortage_mae_mb_when_short") != 1,
             "date_interval_score_not_worse": _sig(dv, "interval_score_all") != 1,
             "brier_renewal_not_worse": _sig(dv, "brier_renewal") != 1}
    a_hyb["pass"] = all(a_hyb.values())
    rules = list(disp)
    a_disp = {"median_error_shown_<=24h": (disp[rules[1]]["median_abs_err_h_shown"] or 1e9) <= 24,
              "false_dates_not_higher": (disp[rules[1]]["false_dates_share_of_shown (no exhaustion)"] or 0)
              <= (disp[rules[0]]["false_dates_share_of_shown (no exhaustion)"] or 0)}
    a_disp["adopt_consistency_rule"] = all(a_disp.values())
    res["acceptance"] = {"demand (qimp vs qsep)": a_dem, "hybrid (hybrid_impR vs hybrid_7d)": a_hyb, "date_display": a_disp,
                         "decision_if_nothing_passes": "keep hybrid_7d; next (after approval): change detection, then rolling horizon"}
    res["seconds"] = round(time.time() - t0)
    res["peak_mb"] = round(peak_mb())
    (p21_dir(name) / "eval.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(args.name)
    print(json.dumps({k: r[k] for k in ("acceptance", "seconds", "peak_mb")}, indent=2, default=str))


if __name__ == "__main__":
    main()

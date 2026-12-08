"""P1 comparison of versions A (current), B (corrected data) and C (B + new features).

    uv run python -m takfi.evaluation.p1_compare --name n10000                 # validation (choice)
    uv run python -m takfi.evaluation.p1_compare --name n10000 --confirm       # + confirmation half

Same snapshots and customers for every version. Two row sets:
- common: mature labels and the OLD eligibility (event not yet happened). Target = event_ahead.
  Every version is scored here; this is the main comparison.
- at_t: mature labels and eligibility from what was known at t (adds snapshots where the event had
  happened but was not visible yet). Target = target_at_t. Published as a supplement.
Thresholds: each version's own, chosen on validation (highest recall_24h with false alerts <= cap);
A is also shown at its approved 0.91. Uncertainty: paired bootstrap over customers (the same
resample for every version), 95% intervals of each metric and of the differences B-A, C-B, C-A.
validation chooses; confirm (half of the calibration customers, never used by B or C) confirms.
A's isotonic calibration was fitted on ALL calibration customers, so A's Brier/ECE on confirm is
optimistic (its ranking metrics are not affected).
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from takfi.evaluation.metrics import cycle_alerts, pick_threshold, pr_curve
from takfi.generator.run import OUTPUT_DIR
from takfi.models.p1 import load_p1, load_p1_table, p1_dir
from takfi.models.train import KINDS, PROB_GRID

VERSIONS = ("A", "B", "C", "D")
LABEL_COLS = ["customer_id", "cycle_index", "t", "role", "p1_role", "label_mature", "already_event", "event_ahead",
              "eligible_at_t", "target_at_t", "event_at", "scenario", "cv", "tenure_at_start", "history_days_full",
              *(f"{k}_next_mb" for k in KINDS), *(f"{k}_next_ok" for k in KINDS)]
PRED_COLS = ["p_cal", *(f"{k}_{q}" for k in KINDS for q in ("p10", "p50", "p90"))]


def load(name: str) -> pd.DataFrame:
    t = load_p1_table(name, LABEL_COLS)
    t = t[t.p1_role.isin(["validation", "confirm"]) & t.label_mature].reset_index(drop=True)
    key = ["customer_id", "t"]
    for v in VERSIONS:
        path = (OUTPUT_DIR / name / "model" / "predictions_dev.parquet") if v == "A" else (p1_dir(name) / v / "predictions_dev.parquet")
        p = pd.read_parquet(path, columns=key + PRED_COLS).rename(columns={c: f"{v}_{c}" for c in PRED_COLS})
        t = t.merge(p, on=key, how="left", validate="one_to_one")
        assert t[f"{v}_p_cal"].notna().all(), f"{v}: missing predictions"
    return t


def row_set(t: pd.DataFrame, role: str, kind: str) -> pd.DataFrame:
    r = t[t.p1_role == role]
    if kind == "common":
        return r[~r.already_event].assign(y=lambda d: d.event_ahead.astype(int))
    # row-level metrics use the at-t target; an alert after the true event still counts as too late
    return r[r.eligible_at_t].assign(y=lambda d: d.target_at_t.astype(int))


def threshold(df: pd.DataFrame, p: pd.Series, cap: float) -> float | None:
    return pick_threshold(pr_curve(df, p, PROB_GRID), false_alert_rate=cap)


def _cycle_counts(df: pd.DataFrame, alert: pd.Series) -> pd.DataFrame:
    c = cycle_alerts(df, alert)
    had, al = c.event_at.notna(), c.first_alert_at.notna()
    c24 = had & al & (c.lead_hours >= 24)
    return pd.DataFrame({"customer_id": c.customer_id, "cycles": 1, "had": had, "alerted": al, "caught": had & al,
                         "caught_24": c24, "lead": c.lead_hours.where(had & al)})


def _per_customer(df: pd.DataFrame, v: str, th: float | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-customer sums for every additive metric, and the cycle table (for lead medians)."""
    p, y = df[f"{v}_p_cal"].to_numpy(), df.y.to_numpy()
    bins = np.minimum((p * 10).astype(int), 9)
    cols = {"n": np.ones(len(df)), "se": (p - y) ** 2}
    for b in range(10):
        m = bins == b
        cols[f"bn{b}"], cols[f"bp{b}"], cols[f"by{b}"] = m * 1.0, np.where(m, p, 0), np.where(m, y, 0)
    for k in KINDS:
        ok = df[f"{k}_next_ok"].to_numpy(bool) & df[f"{k}_next_mb"].notna().to_numpy()
        yy = df[f"{k}_next_mb"].to_numpy(float)
        lo, mid, hi = (df[f"{v}_{k}_{q}"].to_numpy(float) for q in ("p10", "p50", "p90"))
        cols[f"{k}_qn"] = ok * 1.0
        cols[f"{k}_cov"] = np.where(ok, (lo <= yy) & (yy <= hi), 0)
        for a, q in ((0.1, lo), (0.5, mid), (0.9, hi)):
            d = yy - q
            cols[f"{k}_pin{a}"] = np.where(ok, np.maximum(a * d, (a - 1) * d), 0)
    per = pd.DataFrame(cols).assign(customer_id=df.customer_id.to_numpy()).groupby("customer_id").sum()
    if th is None:
        cyc = pd.DataFrame(columns=["customer_id", "cycles", "had", "alerted", "caught", "caught_24", "lead"])
    else:
        cyc = _cycle_counts(df, pd.Series(p >= th, index=df.index))
    per = per.join(cyc.drop(columns="lead").groupby("customer_id").sum(), how="left").fillna(0)
    return per, cyc


def _metrics(s: dict) -> dict:
    """From summed counts (one resample or the full data) to metrics."""
    out = {"brier": s["se"] / s["n"]}
    ece = 0.0
    for b in range(10):
        if s[f"bn{b}"] > 0:
            ece += abs(s[f"bp{b}"] - s[f"by{b}"])
    out["ece"] = ece / s["n"]
    al, had = max(s["alerted"], 1), max(s["had"], 1)
    prec, prec24 = s["caught"] / al, s["caught_24"] / al
    rec, rec24 = s["caught"] / had, s["caught_24"] / had
    f1 = lambda a, b: 2 * a * b / (a + b) if a + b else 0.0
    out |= {"precision": prec, "false_alert_rate": 1 - prec, "recall_any": rec, "recall_24h": rec24,
            "precision_24h": prec24, "f1_any": f1(prec, rec), "f1_24h": f1(prec24, rec24)}
    for k in KINDS:
        qn = max(s[f"{k}_qn"], 1)
        out[f"{k}_coverage_p10_p90"] = s[f"{k}_cov"] / qn
        out[f"{k}_pinball_mean"] = sum(s[f"{k}_pin{a}"] for a in (0.1, 0.5, 0.9)) / 3 / qn
    return out


def evaluate(df: pd.DataFrame, ths: dict, cfg: dict, label: str) -> dict:
    """Metrics of every version on the same rows, with paired customer-bootstrap intervals."""
    cust = df.customer_id.unique()
    idx = {c: i for i, c in enumerate(cust)}
    ci = df.customer_id.map(idx).to_numpy()
    B, rng = cfg["bootstrap"]["resamples"], np.random.default_rng(cfg["bootstrap"]["seed"])
    W = rng.multinomial(len(cust), np.full(len(cust), 1 / len(cust)), size=B).astype(float)  # resample x customer
    res, boots = {}, {}
    for v, th in ths.items():
        src = v.split("@")[0]
        per, cyc = _per_customer(df, src, th)
        per = per.reindex(cust).fillna(0)
        full = _metrics(per.sum().to_dict())
        full["average_precision"] = float(average_precision_score(df.y, df[f"{src}_p_cal"]))
        full["threshold"] = th
        full["cycles"], full["event_cycles"], full["alerts"] = (int(per[c].sum()) for c in ("cycles", "had", "alerted"))
        full["median_lead_hours"] = float(cyc.lead.median()) if len(cyc) else float("nan")
        full["median_lead_24h"] = float(cyc.lead[cyc.lead >= 24].median()) if len(cyc) else float("nan")
        sums = W @ per.to_numpy()
        bm = {k: np.array([_metrics(dict(zip(per.columns, row)))[k] for row in sums]) for k in _metrics(per.sum().to_dict())}
        bm["average_precision"] = np.array([average_precision_score(df.y, df[f"{src}_p_cal"], sample_weight=W[b, ci])
                                            for b in range(min(B, 200))])
        boots[v] = bm
        res[v] = {k: (round(x, 5) if isinstance(x, float) else x) for k, x in full.items()}
        res[v]["ci95"] = {k: [round(float(np.quantile(a, 0.025)), 5), round(float(np.quantile(a, 0.975)), 5)] for k, a in bm.items()}
    diffs = {}
    for a, b in (("B", "A"), ("C", "B"), ("C", "A"), ("D", "B"), ("D", "C"), ("D", "A")):
        if a in boots and b in boots:
            diffs[f"{a}-{b}"] = {}
            for k in boots[a]:
                n = min(len(boots[a][k]), len(boots[b][k]))
                d = boots[a][k][:n] - boots[b][k][:n]
                lo, hi = np.quantile(d, [0.025, 0.975])
                diffs[f"{a}-{b}"][k] = {"diff": round(res[a][k] - res[b][k], 5) if res[a].get(k) is not None else None,
                                        "ci95": [round(float(lo), 5), round(float(hi), 5)],
                                        "excludes_0": bool(lo > 0 or hi < 0)}
    return {"rows": len(df), "customers": len(cust), "label": label, "versions": res, "paired_differences": diffs}


def segments(df: pd.DataFrame, ths: dict, cfg: dict) -> dict:
    seg = {"high volatility (cv >= 0.6)": df.cv >= 0.6,
           "cold start (tenure < 60 days at start)": df.tenure_at_start < 60,
           "short own history (< 3 full days in 28)": df.history_days_full < 3,
           "sudden change scenarios": df.scenario.isin(cfg["sudden_change_scenarios"])}
    small = dict(cfg, bootstrap={"resamples": 200, "seed": cfg["bootstrap"]["seed"]})
    return {k: evaluate(df[m], ths, small, k) for k, m in seg.items() if m.any()}


def ablation_scores(name: str, cfg: dict) -> dict:
    """Validation (common rows): each ablation variant against C_full, raw probabilities (no
    isotonic: the same for all variants), paired customer bootstrap of the differences."""
    t = load_p1_table(name, LABEL_COLS)
    t = t[(t.p1_role == "validation") & t.label_mature & ~t.already_event].reset_index(drop=True)
    pr = pd.read_parquet(p1_dir(name) / "ablation" / "predictions_raw.parquet")
    t = t.merge(pr, on=["customer_id", "t"], how="left", validate="one_to_one")
    t["y"] = t.event_ahead.astype(int)
    variants = [c for c in pr.columns if c not in ("customer_id", "t")]
    cust = t.customer_id.unique()
    ci = t.customer_id.map({c: i for i, c in enumerate(cust)}).to_numpy()
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    W = rng.multinomial(len(cust), np.full(len(cust), 1 / len(cust)), size=200).astype(float)
    out, boot = {}, {}
    for v in variants:
        p = t[v].to_numpy()
        th = threshold(t, t[v], cfg["selection"]["far_cap"])
        cyc = _cycle_counts(t, pd.Series(p >= th, index=t.index)) if th is not None else None
        per = cyc.drop(columns="lead").groupby("customer_id").sum().reindex(cust).fillna(0) if cyc is not None else None
        se = pd.Series((p - t.y.to_numpy()) ** 2).groupby(ci).agg(["sum", "count"]).reindex(range(len(cust))).fillna(0).to_numpy()
        b_ap = np.array([average_precision_score(t.y, p, sample_weight=W[b, ci]) for b in range(len(W))])
        b_br = (W @ se[:, 0]) / (W @ se[:, 1])
        b_rec = (W @ per.caught_24.to_numpy()) / np.maximum(W @ per.had.to_numpy(), 1) if per is not None else np.zeros(len(W))
        boot[v] = {"average_precision": b_ap, "brier_raw": b_br, "recall_24h_at_far_cap": b_rec}
        out[v] = {"average_precision": float(average_precision_score(t.y, p)), "brier_raw": float(np.mean((p - t.y) ** 2)),
                  "threshold": th,
                  "recall_24h_at_far_cap": float(per.caught_24.sum() / max(per.had.sum(), 1)) if per is not None else None}
    for v in variants:
        if v == "C_full":
            continue
        out[v]["minus_C_full"] = {}
        for k in boot[v]:
            d = boot[v][k] - boot["C_full"][k]
            lo, hi = np.quantile(d, [0.025, 0.975])
            out[v]["minus_C_full"][k] = {"diff": float(np.mean(d)), "ci95": [float(lo), float(hi)], "excludes_0": bool(lo > 0 or hi < 0)}
    return {"rows": len(t), "customers": len(cust), "variants": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--confirm", action="store_true", help="also score the confirmation half (once)")
    parser.add_argument("--ablation", action="store_true", help="score the ablation variants only")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_p1()
    if args.ablation:
        r = ablation_scores(args.name, cfg)
        (p1_dir(args.name) / "ablation" / "ablation_scores.json").write_text(json.dumps(r, indent=2, default=str))
        print(json.dumps(r, indent=1, default=str))
        return
    t = load(args.name)
    out = {"note": __doc__.split("\n\n")[1], "sets": {}}
    for kind in ("common", "at_t"):
        val = row_set(t, "validation", kind)
        ths = {v: threshold(val, val[f"{v}_p_cal"], cfg["selection"]["far_cap"]) for v in VERSIONS}
        ths["A@0.91"] = cfg["selection"]["reference_threshold"]
        res = {"thresholds_chosen_on_validation": ths, "validation": evaluate(val, ths, cfg, f"validation/{kind}")}
        if kind == "common":
            res["validation_segments"] = segments(val, ths, cfg)
        if args.confirm:
            res["confirm"] = evaluate(row_set(t, "confirm", kind), ths, cfg, f"confirm/{kind}")
            if kind == "common":
                res["confirm_segments"] = segments(row_set(t, "confirm", kind), ths, cfg)
        out["sets"][kind] = res
        print(kind, json.dumps({v: {k: res["validation"]["versions"][v][k] for k in
                                    ("average_precision", "brier", "ece", "recall_24h", "false_alert_rate", "f1_24h")}
                                for v in res["validation"]["versions"]}, indent=1), flush=True)
    path = p1_dir(args.name) / f"p1_compare{'_confirm' if args.confirm else ''}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("written", path)


if __name__ == "__main__":
    main()

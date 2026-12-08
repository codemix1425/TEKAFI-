"""P2 Monte Carlo on the reference rows: the corrected recency bootstrap, re-measured with the
P2 outputs (horizon probabilities, cumulative demand per horizon), and two rescaled variants.

    uv run python -m takfi.evaluation.p2_mc --name n10000

Same 2,000 weighted validation snapshots and the same seeds as forecast_validation_rows, so the
plain variant must reproduce the stored recency results.
Rescaled variants (rank-preserving, per data type): the bootstrap paths keep their own shape
(general/social pairing, time order, hour and weekday pattern, sudden changes inside the drawn
days); only the SIZE of each path's future demand of one type is moved to the direct model's
distribution, by rank: path with rank r gets the direct model's quantile at (r + 0.5) / n
(piecewise linear through P10/P50/P90, linear tails, >= 0). This is an empirical copula with new
margins, not independent marginal quantiles added together. Then the engine runs as before
(validity, fallback, pending periods, balance uncertainty).
- hybrid_R:  margins = direct quantiles of demand to renewal
- hybrid_7d: factor from the first min(7 days, time left) applied to the whole path
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from takfi.decision import montecarlo as mc
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run, run_catalogs
from takfi.models.p2 import KINDS, hz_names, load_p2, p2_dir

# variant -> (direct family, window): window None = plain bootstrap, "R" = to renewal, "7d" = first 7 days
VARIANTS = {"recency": (None, None), "hybrid_R": ("qsep", "R"), "hybrid_7d": ("qsep", "7d")}
VARIANTS_P21 = {"recency": (None, None), "hybrid_7d": ("qsep", "7d"), "hybrid_impR": ("qimp", "R"), "hybrid_imp7d": ("qimp", "7d")}
_G: dict = {}


def _init(payload):
    _G.update(payload)


def rank_targets(x: np.ndarray, q: tuple[float, float, float]) -> np.ndarray:
    """Value of the direct distribution at each path's rank (ties broken by order)."""
    n = len(x)
    u = (np.argsort(np.argsort(x, kind="stable"), kind="stable") + 0.5) / n
    q10, q50, q90 = q
    lo_slope, hi_slope = (q50 - q10) / 0.4, (q90 - q50) / 0.4
    v = np.where(u < 0.5, q50 - (0.5 - u) * lo_slope, q50 + (u - 0.5) * hi_slope)
    return np.maximum(v, 0)


def rescale(paths: np.ndarray, n_pending: int, n_window: int, quantiles: dict) -> np.ndarray:
    """paths: sims x periods x 2 (pending first). quantiles: kind -> (q10, q50, q90) of the demand
    over the first n_window future periods. The factor of each path and kind multiplies its whole
    future (pending periods are the past: left as drawn)."""
    out = paths.copy()
    fut = out[:, n_pending:, :]
    for i, k in enumerate(KINDS):
        tot = fut[:, :n_window, i].sum(axis=1)
        target = rank_targets(tot, quantiles[k])
        f = np.where(tot > 0, target / np.maximum(tot, 1e-9), 1.0)
        fut[:, :, i] *= f[:, None]
    return out


def dependence(fut: np.ndarray, hl: float) -> dict:
    """Across-path dependence of one forecast (fut: sims x future periods x kinds):
    general/social correlation of the totals (Pearson, Spearman), correlation between the first
    7 days and the rest, and lag-1 autocorrelation of daily totals inside paths (mean over paths)."""
    from scipy.stats import spearmanr
    g, s = fut[:, :, 0].sum(1), fut[:, :, 1].sum(1)
    out = {}
    ok = g.std() > 0 and s.std() > 0
    out["corr_gs_pearson"] = float(np.corrcoef(g, s)[0, 1]) if ok else np.nan
    out["corr_gs_spearman"] = float(spearmanr(g, s).statistic) if ok else np.nan
    n7 = int(np.ceil(min(168, hl) / 6))
    a, b = fut[:, :n7].sum(axis=(1, 2)), fut[:, n7:].sum(axis=(1, 2))
    out["corr_7d_rest"] = float(np.corrcoef(a, b)[0, 1]) if fut.shape[1] > n7 + 4 and a.std() > 0 and b.std() > 0 else np.nan
    nd = fut.shape[1] // 4
    if nd >= 3:
        d = fut[:, :nd * 4].sum(axis=2).reshape(len(fut), nd, 4).sum(axis=2)
        x, y = d[:, :-1] - d[:, :-1].mean(1, keepdims=True), d[:, 1:] - d[:, 1:].mean(1, keepdims=True)
        den = np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
        out["lag1_daily_autocorr"] = float(np.nanmean(np.where(den > 0, (x * y).sum(1) / np.where(den > 0, den, 1), np.nan)))
    else:
        out["lag1_daily_autocorr"] = np.nan
    return out


def _summ(prefix: str, ex, de, fut, hl, names, horizons) -> dict:
    p = mc.Paths(ex, de, fut.sum(axis=(1, 2)), 0)
    row = {f"{prefix}_p": p.p_exhaust, **{f"{prefix}_h{q}": p.quantile_hours(q / 100) for q in (10, 50, 90)},
           **{f"{prefix}_def{q}": float(np.quantile(de, q / 100)) for q in (10, 50, 90)},
           **{f"{prefix}_dem{q}": float(np.quantile(p.demand_mb, q / 100)) for q in (10, 50, 90)}}
    for h, nm in zip(horizons + [None], names):
        hh = hl if h is None else min(h, hl)
        row[f"{prefix}_F_{nm}"] = float((ex < hh).mean())
        n = int(np.ceil(hh / 6))
        inside = np.ones(len(fut), bool)
        for i, k in enumerate(KINDS):
            c = fut[:, :n, i].sum(axis=1)
            qs = np.quantile(c, [0.1, 0.5, 0.9])
            for q, v in zip((0.1, 0.5, 0.9), qs):
                row[f"{prefix}_{k}_{nm}_{q}"] = float(v)
            inside &= (qs[0] <= c) & (c <= qs[2])
        tot = fut[:, :n].sum(axis=(1, 2))
        for q in (0.1, 0.5, 0.9):
            row[f"{prefix}_sum_{nm}_{q}"] = float(np.quantile(tot, q))
        row[f"{prefix}_joint_{nm}"] = float(inside.mean())   # predicted P(both kinds inside their own bands)
    row |= {f"{prefix}_{k}": v for k, v in dependence(fut, hl).items()}
    return row


def _one(r: dict) -> dict:
    g = _G
    c, t = r["customer_id"], r["t"]
    plan = g["plan"][c]
    renewal = r["renewal"]
    ctx = mc.prepare(plan, g["rec"][c], g["grants"][c], g["debits"][c], r["cycle_start"], renewal, t)
    hl = (renewal - t).total_seconds() / 3600
    row = {"customer_id": c, "t": t, "n_pending": len(ctx.pending)}
    d = mc.draw(ctx, "recency", g["n_sims"], np.random.default_rng(r["seed"]), t, g["pool"], None)
    if d is None:
        row["ok"] = False
        return row
    paths, source, regime, n = d
    npend = len(ctx.pending)
    row |= {"ok": True, "src": source, "regime": regime}
    for v, window in g["variants"].items():
        if window is None:
            P = paths
        else:
            q = r.get("q")
            if q is None:
                continue
            nw = len(ctx.future) if window == "R" else int(np.ceil(min(168, hl) / 6))
            P = rescale(paths, npend, nw, q[v])
        ex, de = mc.run_paths(ctx.wallet, ctx.times, P, t)
        row |= _summ(v, ex, de, P[:, npend:], hl, g["names"], g["horizons"])
    return row


def _chunk(rs):
    return [_one(r) for r in rs]


def run(name: str, n_sims: int = 200, workers: int = 24, p21: bool = False) -> pd.DataFrame:
    cfg = load_p2()
    names, H = hz_names(cfg), cfg["horizons_h"]
    ref = pd.read_parquet(OUTPUT_DIR / name / "model" / "forecast_validation_rows.parquet")
    variants = VARIANTS_P21 if p21 else VARIANTS
    out_dir = (OUTPUT_DIR / name / "p21") if p21 else p2_dir(name)
    pred = pd.read_parquet(p2_dir(name) / "predictions.parquet")
    if p21:
        pred = pred.merge(pd.read_parquet(out_dir / "predictions.parquet"), on=["customer_id", "t"], how="left", validate="one_to_one")
    t = load_dev_run(name)
    cats = run_catalogs(name)
    tab = pd.read_parquet(OUTPUT_DIR / name / "p1" / "model_table_dev.parquet", columns=["customer_id", "t", "cycle_index"])
    ref = ref.merge(tab, on=["customer_id", "t"], how="left", validate="one_to_one")
    cyc = t["billing_cycles"].set_index(["customer_id", "cycle_index"])[["cycle_start", "renewal_date"]]
    ref = ref.join(cyc.rename(columns={"renewal_date": "renewal"}), on=["customer_id", "cycle_index"])
    pq = pred.set_index(["customer_id", "t"])
    subs = t["subscriptions"].merge(t["customers"], on="customer_id").set_index("customer_id")
    plan_of = {c: cats[r.operator].plans[r.plan_id] for c, r in subs.iterrows()}
    groups = pd.read_csv(OUTPUT_DIR / name / "split_manifest.csv", index_col=0).group
    donors = groups.index[groups == "train"]
    pool = mc.build_donor_pool(t["usage_records"], {c: plan_of[c].plan_id for c in donors},
                               {c: plan_of[c].social_fallback_to_general for c in donors})
    ids = set(ref.customer_id)
    sub = lambda df: {c: x for c, x in df[df.customer_id.isin(ids)].groupby("customer_id")}
    payload = {"rec": sub(t["usage_records"]), "grants": sub(t["allowance_grants"]), "debits": sub(t["allowance_debits"]),
               "plan": {c: plan_of[c] for c in ids}, "pool": pool, "n_sims": n_sims, "names": names, "horizons": H,
               "variants": {v: w for v, (_, w) in variants.items()}}
    del t
    tasks = []
    for k, r in enumerate(ref.itertuples()):
        key = (r.customer_id, r.t)
        q = None
        if key in pq.index:
            x = pq.loc[key]
            q = {v: {kd: tuple(float(x[f"{fam}_{kd}_{'renewal' if w == 'R' else '168h'}_{a}"]) for a in cfg["quantiles"]) for kd in KINDS}
                 for v, (fam, w) in variants.items() if fam is not None}
        tasks.append({"customer_id": r.customer_id, "t": r.t, "cycle_start": r.cycle_start, "renewal": r.renewal,
                      "seed": k, "q": q})  # seed = row position, as in forecast_eval.simulate
    chunks = [tasks[i:i + 10] for i in range(0, len(tasks), 10)]
    out, t0 = [], time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(payload,)) as ex:
        for k, res in enumerate(ex.map(_chunk, chunks)):
            out.extend(res)
            if (k + 1) % 50 == 0:
                print(f"{(k + 1) * 10} snapshots ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(out)
    df.to_parquet(out_dir / "mc_rows.parquet", index=False)
    # the plain variant must reproduce the stored reference
    m = ref[["customer_id", "t", "recency_h50", "recency_p"]].merge(df[["customer_id", "t", "recency_h50", "recency_p"]],
                                                                    on=["customer_id", "t"], suffixes=("_old", "_new"))
    same = np.isclose(m.recency_h50_old.fillna(-1), m.recency_h50_new.fillna(-1)) & np.isclose(m.recency_p_old, m.recency_p_new)
    sim = m.recency_p_old.notna() | m.recency_p_new.notna()
    info = {"rows": len(df), "seconds": round(time.time() - t0), "rows_with_simulation": int(sim.sum()),
            "reproduces_reference_share_of_simulated": float(same[sim].mean())}
    (out_dir / "mc_info.json").write_text(json.dumps(info, indent=2))
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--p21", action="store_true", help="P2.1 variants (qimp), output in p21/")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run(args.name, args.sims, args.workers, args.p21)
    print(open(OUTPUT_DIR / args.name / ("p21" if args.p21 else "p2") / "mc_info.json").read())


if __name__ == "__main__":
    main()

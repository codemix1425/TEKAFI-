"""Development evaluation of the long-horizon forecast (exhaustion date, shortage) and of the
recommendation built on it. The test set is never read here.

    uv run python -m takfi.evaluation.forecast_eval --name n10000 --stage select
    uv run python -m takfi.evaluation.forecast_eval --name n10000 --stage validation
    uv run python -m takfi.evaluation.forecast_eval --name n10000 --stage holdout

Stages (each a stratified sample of snapshots before the event, cycles 1-2):
- select: TRAIN customers. The Monte Carlo fits nothing on them, so they are independent
  development data for it: choose the bootstrap strategy, calibrate the interval widths and the
  low-confidence rule here. Cold-start donors exclude the customer itself.
- validation: the same 2,000 validation snapshots as the previous round; every strategy compared.
- holdout: CALIBRATION customers, never used for any Monte Carlo decision: confirms the choice.
References (simulation only), both from the exact wallet at t, through the engine:
- "btruth" (primary, behavioral): the customer's INTENT with the generator's rationing recomputed
  for every policy (montecarlo.behavioral_replay), so buying or not changes demand as it did when
  the data was generated.
- "truth" (previous round, fixed demand): the demand recorded under the historical purchases,
  replayed unchanged. Kept only to separate the effect of the fixes from the effect of the reference.
Raw tables are read through load_dev_run (no test customer is ever loaded) and the plan rules come
from the run's manifest (run_catalogs). Sample weights undo the oversampling of the strata
(scenario x event ahead): "weighted" = population estimate, "enriched" = the sample as drawn.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from takfi.decision import montecarlo as mc
from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run, load_table, rows, run_catalogs

STAGES = {"select": "train", "validation": "validation", "holdout": "calibration"}
STRATEGIES = mc.STRATEGIES
REFS = ("btruth", "truth")      # behavioral reference (primary), fixed-demand reference (previous round)
REC_REFS = {"b": "btruth", "f": "truth"}
MIN_PER_STRATUM = 25
SAFETY = (0.5, 0.8, 0.9)        # advertised probability that the recommendation covers until renewal
POLICY_SAFETY = 0.8             # the level the product uses
COVER_TARGET = 0.8              # nominal coverage of the P10-P90 band
DATE_ERROR_MAX_H = 24           # low-confidence rule: shown dates must have median error <= 1 day (select set)
TAU_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
CAL_BINS = (0.0, 0.1, 0.5, 1.01)  # calibration groups by the predicted exhaustion probability (known at t)
HORIZON_BINS = ([0, 48, 168, 336, np.inf], ["<2d", "2-7d", "7-14d", ">14d"])


# ------------------------------------------------------------------ samples
def stratified_sample(pop: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Strata = scenario x (exhaustion ahead or not). At least MIN_PER_STRATUM per stratum (when
    available), the rest proportional to the stratum's size. Adds the population weight."""
    strata = pop.groupby(["scenario", "event_ahead"]).groups
    extra = max(n - MIN_PER_STRATUM * len(strata), 0)
    parts = []
    for i, (key, idx) in enumerate(sorted(strata.items())):
        take = min(len(idx), MIN_PER_STRATUM + int(round(extra * len(idx) / len(pop))))
        part = pop.loc[idx].sample(take, random_state=seed + i)
        parts.append(part.assign(weight=len(idx) / take))
    s = pd.concat(parts)
    s["weight"] *= len(s) / s.weight.sum()
    return s


def composition(pop: pd.DataFrame, sample: pd.DataFrame) -> dict:
    out = {}
    for name, col in (("scenario", "scenario"), ("event_ahead", "event_ahead")):
        out[name] = pd.DataFrame({"population": pop[col].value_counts(normalize=True),
                                  "sample": sample[col].value_counts(normalize=True),
                                  "sample_weighted": sample.groupby(col).weight.sum() / sample.weight.sum()}
                                 ).round(3).astype(object).to_dict()
    for name, col in (("usage_7d_quartile", "general_avg_7d_mb"), ("balance_left_quartile", "general_left_share")):
        edges = pop[col].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy().copy()
        edges[0], edges[-1] = -np.inf, np.inf
        q = lambda s: pd.cut(s, np.unique(edges), labels=False).value_counts(normalize=True).sort_index()
        out[name] = {"population": q(pop[col]).round(3).to_dict(), "sample": q(sample[col]).round(3).to_dict()}
    return out


def old_rate_method(sample: pd.DataFrame, model_dir) -> pd.DataFrame:
    """The method before the revision: quantiles of the usage RATE until renewal (models kept in
    model/old_rate_to_renewal/, trained on train customers), date = balance / rate."""
    import lightgbm as lgb
    from takfi.features.model_features import ALL_FEATURES
    d = model_dir / "old_rate_to_renewal"
    rate = {(k, q): lgb.Booster(model_file=str(d / f"quantile_{k}_{q}.txt")).predict(sample[ALL_FEATURES])
            for k in ("general", "social") for q in (0.1, 0.5, 0.9)}
    for k in ("general", "social"):
        r = np.sort(np.clip(np.column_stack([rate[(k, q)] for q in (0.1, 0.5, 0.9)]), 0, None), axis=1)
        for i, q in enumerate((0.1, 0.5, 0.9)):
            rate[(k, q)] = r[:, i]
    periods = sample.hours_left.to_numpy() / 6
    bal_g = sample.general_balance_est_mb.to_numpy(dtype=float)
    bal_s = np.nan_to_num(sample.social_balance_est_mb.to_numpy(dtype=float), nan=np.inf)
    out = pd.DataFrame(index=sample.index)
    for q, name in ((0.9, "h10"), (0.5, "h50"), (0.1, "h90")):  # high rate -> early date
        h = 6 * bal_g / np.maximum(rate[("general", q)], 1e-6)
        out[f"old_rate_{name}"] = np.where(h < sample.hours_left, h, np.inf)
    for q, name in ((0.1, "def10"), (0.5, "def50"), (0.9, "def90")):
        over = np.maximum(rate[("social", q)] * periods - bal_s, 0) * sample.social_fallback.to_numpy()
        out[f"old_rate_{name}"] = np.maximum(rate[("general", q)] * periods + over - bal_g, 0)
    for q, name in ((0.1, "dem10"), (0.5, "dem50"), (0.9, "dem90")):
        out[f"old_rate_{name}"] = (rate[("general", q)] + rate[("social", q)]) * periods
    out["old_rate_ok"] = True
    return out


# ------------------------------------------------------------------ parallel simulation
_G: dict = {}


def _init(payload: dict) -> None:
    _G.update(payload)


def _actions(cat) -> list[tuple]:
    """No purchase, or one / two add-ons bought now; cheapest first."""
    addons = sorted(cat.addons.values(), key=lambda a: a.addon_id)
    acts = [()] + [c for k in (1, 2) for c in combinations_with_replacement(addons, k)]
    return sorted(acts, key=lambda a: (sum(x.price_halala for x in a), len(a), tuple(x.addon_id for x in a)))


def _min_reduction(fn, iters: int = 7) -> float:
    """Smallest share of future demand to give up so that fn(reduce) has no shortage (bisection)."""
    if fn(0.0) == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if fn(mid) == 0 else (mid, hi)
    return hi


def partial_choice(p_cover: dict, exp_def: dict, cost) -> tuple:
    """When no action reaches the safety level: the smallest expected remaining shortage, then the
    best chance of full cover, then the lowest price (never 'cheapest first' while still short)."""
    return min(p_cover, key=lambda a: (exp_def[a], -p_cover[a], cost(a)))


def _recommend(ctx, plan, cat, c, t, renewal, seed) -> dict:
    """Choose with the forecast paths, then score every choice against both references.
    The policy's choice never sees the truth; the oracle uses the same action set."""
    g = _G
    paths = mc.draw(ctx, g["chosen"], g["rec_sims"], np.random.default_rng(seed), t, g["pool"],
                    c if g["exclude"] else None)[0]
    gr, de, tp, prof = g["grants"][c], g["debits"][c], g["truth"][c], g["profile"][c]
    replay = {"b": lambda a=(), **kw: mc.behavioral_replay(plan, prof, gr, de, tp, t, renewal, a, **kw),
              "f": lambda a=(), **kw: mc.truth_replay(plan, gr, de, tp, t, renewal, a, **kw)}
    acts = _actions(cat)
    cost = lambda a: sum(x.price_halala for x in a)
    ids = lambda a: ",".join(x.addon_id for x in a)
    out = {"customer_id": c, "t": t}

    # cheapest action per advertised level (cost order; stop once every level is settled)
    pc, mdef, choice = {}, {}, {}
    for a in acts:
        _, dfc = mc.run_paths(ctx.wallet, ctx.times, paths, t, a)
        pc[a], mdef[a] = float((dfc == 0).mean()), float(dfc.mean())
        for s_ in SAFETY:
            if s_ not in choice and pc[a] >= s_:
                choice[s_] = a
        if len(choice) == len(SAFETY):
            break
    best_partial = partial_choice(pc, mdef, cost)
    for s_ in SAFETY:
        a = choice.get(s_, best_partial)
        k = f"s{int(s_ * 100)}"
        out |= {f"{k}_reached": s_ in choice, f"{k}_p_cover": pc[a], f"{k}_exp_def": mdef[a],
                f"{k}_bought": ids(a), f"{k}_cost": cost(a)}
    a_wait = choice.get(POLICY_SAFETY, best_partial)
    out["wait_bought"] = ids(a_wait)
    # historical ("usual") purchases after t, for the behavioral reference
    hist = g["purchases"].get(c)
    hist = hist[(hist.purchased_at >= t) & (hist.purchased_at < renewal)] if hist is not None else None
    sched = tuple((x.purchased_at, cat.addons[x.addon_id]) for x in hist.itertuples()) if hist is not None else ()
    out["usual_cost"] = sum(a.price_halala for _, a in sched)

    for R, fn in replay.items():
        cache = {}

        def tdef(a, fn=fn, cache=cache):
            if a not in cache:
                cache[a] = fn(a)["deficit_mb"]
            return cache[a]

        none = fn()
        cache[()] = none["deficit_mb"]
        out |= {f"{R}_def_none": none["deficit_mb"], f"{R}_exhaust_h": none["exhaust_hours"]}
        for s_ in SAFETY:
            out[f"{R}_s{int(s_ * 100)}_def_after"] = tdef(choice.get(s_, best_partial))
        if a_wait:
            w = fn(buy_on_exhaustion=a_wait)
            out |= {f"{R}_wait_cost": cost(a_wait) if w["paid_later"] else 0, f"{R}_wait_def_after": w["deficit_mb"]}
        else:
            out |= {f"{R}_wait_cost": 0, f"{R}_wait_def_after": none["deficit_mb"]}
        oracle = next((a for a in acts if tdef(a) == 0), None)
        if oracle is None:
            oracle = min(acts, key=lambda a: (tdef(a), cost(a)))
        out |= {f"{R}_oracle_bought": ids(oracle), f"{R}_oracle_cost": cost(oracle), f"{R}_oracle_def_after": tdef(oracle),
                f"{R}_reduction_needed": _min_reduction(lambda r, fn=fn: fn(reduce=r)["deficit_mb"])}
    out["b_usual_def_after"] = mc.behavioral_replay(plan, prof, gr, de, tp, t, renewal, scheduled=sched)["deficit_mb"]
    # consumption reduction instead of buying: advertised cut (from the forecast paths)
    need = np.array([_min_reduction(lambda r, k=k: mc.run_paths(ctx.wallet, ctx.times, paths[k:k + 1], t, (), r)[1][0])
                     for k in range(len(paths))])
    for s_ in SAFETY:
        out[f"s{int(s_ * 100)}_reduction"] = float(np.quantile(need, s_, method="inverted_cdf"))
    return out


def _one(r: dict) -> tuple[dict, dict | None]:
    g = _G
    c, t = r["customer_id"], r["t"]
    plan = g["plan"][c]
    cat = g["cats"][plan.operator]
    renewal = r["renewal"]
    ctx = mc.prepare(plan, g["rec"][c], g["grants"][c], g["debits"][c], r["cycle_start"], renewal, t)
    tr = mc.truth_replay(plan, g["grants"][c], g["debits"][c], g["truth"][c], t, renewal)
    br = mc.behavioral_replay(plan, g["profile"][c], g["grants"][c], g["debits"][c], g["truth"][c], t, renewal)
    row = {"customer_id": c, "t": t, "own_days": int(ctx.valid.sum()), "n_pending": len(ctx.pending),
           "truth_exhaust_h": tr["exhaust_hours"], "truth_deficit": tr["deficit_mb"], "truth_demand": tr["demand_mb"],
           "btruth_exhaust_h": br["exhaust_hours"], "btruth_deficit": br["deficit_mb"], "btruth_demand": br["demand_mb"]}
    cold = None  # donors do not depend on the strategy: simulate once, copy to the others
    for s in g["strategies"]:
        if cold is not None:
            row |= {s + k[len(cold):]: v for k, v in list(row.items()) if k.startswith(cold + "_")}
            continue
        d = mc.draw(ctx, s, g["n_sims"], np.random.default_rng(r["seed"]), t, g["pool"], c if g["exclude"] else None)
        if d is None:
            row[f"{s}_ok"] = False
            continue
        paths, source, regime, n = d
        ex, de = mc.run_paths(ctx.wallet, ctx.times, paths, t)
        dem = paths[:, len(ctx.pending):].sum(axis=(1, 2))
        p = mc.Paths(ex, de, dem, n, source, regime)
        row |= {f"{s}_ok": True, f"{s}_p": p.p_exhaust, f"{s}_src": source, f"{s}_regime": regime, f"{s}_n": n,
                **{f"{s}_h{q}": p.quantile_hours(q / 100) for q in (10, 50, 90)},
                **{f"{s}_def{q}": float(np.quantile(de, q / 100)) for q in (10, 50, 90)},
                **{f"{s}_dem{q}": float(np.quantile(dem, q / 100)) for q in (10, 50, 90)}}
        if source == "donors":
            cold = s
    rec = None
    if r["do_rec"] and row.get(f"{g['chosen']}_ok"):
        rec = _recommend(ctx, plan, cat, c, t, renewal, r["seed"] + 1)
    return row, rec


def _chunk(rs: list[dict]) -> list:
    return [_one(r) for r in rs]


def simulate(name: str, stage: str, n_rows: int, n_sims: int, rec_sims: int, n_rec: int, strategies, chosen,
             seed: int = 0, workers: int = 24) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = load_dev_run(name)
    cats = run_catalogs(name)
    table = load_table(name)
    pop = rows(table, STAGES[stage])
    preds = pd.read_parquet(OUTPUT_DIR / name / "model" / "predictions_dev.parquet", columns=["customer_id", "t", "p_cal"])
    pop = pop.merge(preds, on=["customer_id", "t"], how="left", validate="one_to_one")
    sample = stratified_sample(pop, n_rows, seed)
    model_dir = OUTPUT_DIR / name / "model"
    (model_dir / f"forecast_{stage}_composition.json").write_text(json.dumps(composition(pop, sample), indent=2, default=str))
    if stage != "select":
        sample = pd.concat([sample, old_rate_method(sample, model_dir)], axis=1)
    del table, pop

    subs = t["subscriptions"].merge(t["customers"], on="customer_id").set_index("customer_id")
    plan_of = {c: cats[r.operator].plans[r.plan_id] for c, r in subs.iterrows()}
    groups = pd.read_csv(OUTPUT_DIR / name / "split_manifest.csv", index_col=0).group
    donors = groups.index[groups == "train"]
    pool = mc.build_donor_pool(t["usage_records"], {c: plan_of[c].plan_id for c in donors},
                               {c: plan_of[c].social_fallback_to_general for c in donors})
    ids = set(sample.customer_id)
    sub = lambda df: {c: g for c, g in df[df.customer_id.isin(ids)].groupby("customer_id")}
    cyc = t["billing_cycles"].set_index(["customer_id", "cycle_index"])[["cycle_start", "renewal_date"]]
    sample = sample.join(cyc.rename(columns={"renewal_date": "renewal"}), on=["customer_id", "cycle_index"])
    rec_rows = set(sample.sample(min(n_rec, len(sample)), random_state=seed + 99).index) if n_rec else set()
    payload = {"rec": sub(t["usage_records"]), "grants": sub(t["allowance_grants"]), "debits": sub(t["allowance_debits"]),
               "truth": sub(t["truth_periods"]), "purchases": sub(t["addon_purchases"]),
               "profile": {c: r for c, r in t["truth_profiles"].set_index("customer_id").loc[sorted(ids)].iterrows()},
               "plan": {c: plan_of[c] for c in ids}, "cats": cats, "pool": pool,
               "strategies": tuple(strategies), "chosen": chosen, "n_sims": n_sims, "rec_sims": rec_sims,
               "exclude": stage == "select"}
    del t
    tasks = [{"customer_id": r.customer_id, "t": r.t, "cycle_start": r.cycle_start, "renewal": r.renewal,
              "seed": seed + k, "do_rec": i in rec_rows}
             for k, (i, r) in enumerate(zip(sample.index, sample.itertuples()))]
    chunks = [tasks[i:i + 10] for i in range(0, len(tasks), 10)]
    out, recs, t0 = [], [], time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(payload,)) as ex:
        for k, res in enumerate(ex.map(_chunk, chunks)):
            for row, rec in res:
                out.append(row)
                if rec:
                    recs.append(rec)
            if (k + 1) % 25 == 0:
                print(f"{(k + 1) * 10} snapshots ({time.time() - t0:.0f}s)", flush=True)
    keep = ["customer_id", "t", "weight", "scenario", "event_ahead", "hours_left", "hours_to_event", "p_cal",
            "general_left_share"] + [c for c in sample.columns if c.startswith("old_rate_")]
    df = sample[keep].reset_index(drop=True).merge(pd.DataFrame(out), on=["customer_id", "t"], validate="one_to_one")
    recs = pd.DataFrame(recs)
    if len(recs):
        recs = recs.merge(df[["customer_id", "t", "weight", "scenario", "hours_left", "p_cal"]], on=["customer_id", "t"])
    return df, recs


# ------------------------------------------------------------------ metrics
def _wmean(x, w) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = np.isfinite(x)
    return float(np.average(x[m], weights=w[m])) if m.any() and w[m].sum() > 0 else np.nan


def _wquantile(x, w, q) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    if len(x) == 0:
        return np.nan
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(o) - 1)])


def _bands(d: pd.DataFrame, m: str, cal: dict | None):
    """Time band in hours capped at the horizon (value hl = no exhaustion) and shortage band;
    calibrated with the margins learned on the select stage when cal is given (normalized CQR, one
    margin per group of predicted exhaustion probability)."""
    hl = d.hours_left.to_numpy(float)
    lo, mid, hi = (np.minimum(d[f"{m}_h{q}"].to_numpy(float), hl) for q in (10, 50, 90))
    dl, dm, dh = (d[f"{m}_def{q}"].to_numpy(float) for q in (10, 50, 90))
    scale = d[f"{m}_dem50"].to_numpy(float) + 1
    if cal:
        grp = _cal_group(d, m)
        mt, ms = np.asarray(cal["time"])[grp], np.asarray(cal["shortage"])[grp]
        lo, hi = np.clip(lo - mt * hl, 0, hl), np.clip(hi + mt * hl, 0, hl)
        lo = np.minimum(lo, hi)
        dl, dh = np.maximum(dl - ms * scale, 0), np.maximum(dh + ms * scale, 0)
        dl = np.minimum(dl, dh)
    return hl, lo, mid, hi, dl, dm, dh


def _cal_group(d: pd.DataFrame, m: str) -> np.ndarray:
    return np.digitize(d[f"{m}_p"].to_numpy(float), CAL_BINS[1:-1])


def calibrate(d: pd.DataFrame, m: str, ref: str = "btruth") -> dict:
    """Per group of predicted exhaustion probability: margins (fraction of the horizon / of the
    predicted demand) so that the band covers COVER_TARGET of the weighted select rows of that group.
    Negative = the raw band was too wide there."""
    hl, lo, _, hi, dl, _, dh = _bands(d, m, None)
    y = np.minimum(d[f"{ref}_exhaust_h"].to_numpy(float), hl)
    st = np.maximum(lo - y, y - hi) / hl
    yd = d[f"{ref}_deficit"].to_numpy(float)
    sd = np.maximum(dl - yd, yd - dh) / (d[f"{m}_dem50"].to_numpy(float) + 1)
    w, grp = d.weight.to_numpy(float), _cal_group(d, m)
    out = {"bins": list(CAL_BINS), "time": [], "shortage": [], "rows": []}
    for k in range(len(CAL_BINS) - 1):
        g = grp == k
        out["time"].append(_wquantile(st[g], w[g], COVER_TARGET) if g.sum() >= 30 else 0.0)
        out["shortage"].append(_wquantile(sd[g], w[g], COVER_TARGET) if g.sum() >= 30 else 0.0)
        out["rows"].append(int(g.sum()))
    return out


def metrics(d: pd.DataFrame, m: str, cal: dict | None = None, weighted: bool = True, ref: str = "btruth") -> dict:
    w = d.weight.to_numpy(float) if weighted else np.ones(len(d))
    hl, lo, mid, hi, dl, dm, dh = _bands(d, m, cal)
    h_true = d[f"{ref}_exhaust_h"].to_numpy(float)
    te = np.isfinite(h_true)
    y = np.minimum(h_true, hl)
    said = mid < hl
    cover = (lo <= y) & (y <= hi)
    err = np.abs(mid - y)
    yd = d[f"{ref}_deficit"].to_numpy(float)
    short = yd > 0
    dcover = (dl <= yd) & (yd <= dh)
    out = {"exhaust_call_accuracy": _wmean(said == te, w),
           "time_coverage": _wmean(cover, w), "time_coverage_exhausting": _wmean(cover[te], w[te]),
           "time_width_h_median": _wquantile(hi - lo, w, 0.5),
           "time_width_h_median_exhausting": _wquantile((hi - lo)[te], w[te], 0.5),
           "band_includes_no_exhaustion": _wmean(hi >= hl, w),
           "time_mae_h_exhausting": _wmean(err[te], w[te]),
           "time_median_abs_err_h_exhausting": _wquantile(err[te], w[te], 0.5),
           "says_none_when_none": _wmean(~said[~te], w[~te]),
           "shortage_coverage": _wmean(dcover, w), "shortage_coverage_when_short": _wmean(dcover[short], w[short]),
           "shortage_width_mb_median_when_short": _wquantile((dh - dl)[short], w[short], 0.5),
           "shortage_mae_mb_when_short": _wmean(np.abs(dm - yd)[short], w[short]),
           "shortage_pinball_p50": _wmean(0.5 * np.abs(yd - dm), w)}
    if cal:
        grp = _cal_group(d, m)
        for k in range(len(CAL_BINS) - 1):
            g = grp == k
            out[f"time_coverage_p_group{k}"] = _wmean(cover[g], w[g])
            out[f"shortage_coverage_p_group{k}"] = _wmean(dcover[g], w[g])
    if f"{m}_p" in d and te.any() and (~te).any():
        out["brier"] = float(brier_score_loss(te, d[f"{m}_p"], sample_weight=w))
        out["ap"] = float(average_precision_score(te, d[f"{m}_p"], sample_weight=w))
    return out


def demand_metrics(d: pd.DataFrame, m: str, ref: str = "btruth") -> dict:
    """Total demand from t to renewal: band coverage, pinball and bias of P50, vs the true demand."""
    y, w = d[f"{ref}_demand"].to_numpy(float), d.weight.to_numpy(float)
    lo, mid, hi = (d[f"{m}_dem{q}"].to_numpy(float) for q in (10, 50, 90))
    te = np.isfinite(d[f"{ref}_exhaust_h"].to_numpy(float))
    return {"demand_coverage": _wmean((lo <= y) & (y <= hi), w),
            "demand_coverage_exhausting": _wmean(((lo <= y) & (y <= hi))[te], w[te]),
            "demand_pinball_p50": _wmean(0.5 * np.abs(y - mid), w),
            "demand_bias_p50_exhausting (pred - true)": _wmean((mid - y)[te], w[te])}


def with_ci(d: pd.DataFrame, fn, n_boot: int = 300, seed: int = 0) -> dict:
    """Point value and 95% interval, resampling CUSTOMERS."""
    point = fn(d)
    groups = [np.asarray(v) for v in d.groupby("customer_id").indices.values()]
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame([fn(d.iloc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])])
                          for _ in range(n_boot)])
    return {k: {"value": v, "ci95": [float(draws[k].quantile(0.025)), float(draws[k].quantile(0.975))]}
            for k, v in point.items()}


def select_strategy(d: pd.DataFrame, ref: str = "btruth") -> tuple[str, pd.DataFrame]:
    """Mean rank over Brier (exhaustion probability), date MAE (exhausting) and shortage pinball, on
    the weighted select set, own-history rows; ties go to the plain baseline."""
    own = d[d[f"{mc.BASELINE}_src"] == "own"]
    tab = pd.DataFrame({s: metrics(own, s, ref=ref) for s in STRATEGIES}).T
    keys = ["brier", "time_mae_h_exhausting", "shortage_pinball_p50"]
    tab["mean_rank"] = tab[keys].rank().mean(axis=1)
    best = tab.mean_rank.min()
    chosen = mc.BASELINE if tab.at[mc.BASELINE, "mean_rank"] == best else str(tab.mean_rank.idxmin())
    return chosen, tab


def low_conf_tau(d: pd.DataFrame, m: str, cal: dict, ref: str = "btruth") -> tuple[float, pd.DataFrame]:
    """Largest relative band width tau such that the dates shown (P50 before renewal and calibrated
    band width <= tau x horizon) have weighted median error <= DATE_ERROR_MAX_H. 0 = never show."""
    hl, lo, mid, hi, *_ = _bands(d, m, cal)
    y = np.minimum(d[f"{ref}_exhaust_h"].to_numpy(float), hl)
    said = mid < hl
    rel = (hi - lo) / hl
    w = d.weight.to_numpy(float)
    tab = []
    for tau in TAU_GRID:
        show = said & (rel <= tau)
        tab.append({"tau": tau, "share_shown_of_said": _wmean(show[said], w[said]),
                    "median_err_h": _wquantile(np.abs(mid - y)[show], w[show], 0.5)})
    tab = pd.DataFrame(tab)
    ok = tab[tab.median_err_h <= DATE_ERROR_MAX_H]
    return (float(ok.tau.max()) if len(ok) else 0.0), tab


def low_confidence(d: pd.DataFrame, m: str, cal: dict, tau: float) -> np.ndarray:
    hl, lo, mid, hi, *_ = _bands(d, m, cal)
    return (hi - lo) / hl > tau


def rec_summary(r: pd.DataFrame, R: str = "b", low_conf: pd.Series | None = None) -> dict:
    """Every rate and mean over ALL recommendation rows (same denominator for every policy and the
    oracle), weighted to the population; R = "b" behavioral or "f" fixed-demand reference. Spend in
    SAR. Regret = policy spend - oracle spend over all rows (negative = spends less than the oracle,
    usually by leaving shortage: read it with the remaining shortage)."""
    w = r.weight.to_numpy(float)
    short = r[f"{R}_def_none"].to_numpy() > 0
    oc = r[f"{R}_oracle_cost"].to_numpy(float)
    odef = r[f"{R}_oracle_def_after"].to_numpy(float)
    out = {"rows": len(r), "customers": int(r.customer_id.nunique()), "short_without_buying": _wmean(short, w),
           "oracle": {"mean_spend_sar": _wmean(oc / 100, w), "covered_all": _wmean(odef == 0, w),
                      "covered_when_short": _wmean((odef == 0)[short], w[short]), "remaining_shortage_mb": _wmean(odef, w)}}

    def pol(cost, def_after, bought, p_cover=None, reached=None):
        cost, def_after, bought = np.asarray(cost, float), np.asarray(def_after, float), np.asarray(bought, bool)
        both = (def_after == 0) & (odef == 0)
        res = {"buys": _wmean(bought, w), "covered_when_short": _wmean((def_after == 0)[short], w[short]),
               "covered_all": _wmean(def_after == 0, w), "unneeded_purchase_share_of_rows": _wmean(bought & ~short, w),
               "unneeded_purchase_share_of_buys": _wmean((~short)[bought], w[bought]) if bought.any() else np.nan,
               "remaining_shortage_mb": _wmean(def_after, w),
               "remaining_shortage_mb_when_short": _wmean(def_after[short], w[short]),
               "mean_spend_sar": _wmean(cost / 100, w),
               "regret_sar_vs_oracle": _wmean((cost - oc) / 100, w),
               "regret_sar_when_both_cover": _wmean(((cost - oc) / 100)[both], w[both])}
        if p_cover is not None:
            reached = np.asarray(reached, bool)
            res["level_reached_share"] = _wmean(reached, w)
            res["advertised_p_cover_mean_when_reached"] = _wmean(np.asarray(p_cover)[reached], w[reached])
            res["actual_cover_when_reached"] = _wmean((def_after == 0)[reached], w[reached])
            res["actual_cover_when_reached_and_short"] = _wmean((def_after == 0)[reached & short], w[reached & short])
        return res

    for s_ in SAFETY:
        k = f"s{int(s_ * 100)}"
        out[f"buy_now_safety_{s_}"] = pol(r[f"{k}_cost"], r[f"{R}_{k}_def_after"], r[f"{k}_bought"] != "",
                                          r[f"{k}_p_cover"], r[f"{k}_reached"])
        red = r[f"{k}_reduction"].to_numpy(float)
        need = r[f"{R}_reduction_needed"].to_numpy(float)
        asks = red > 0
        out[f"reduce_usage_safety_{s_}"] = {
            "asks_to_reduce": _wmean(asks, w), "mean_cut_asked_when_asking": _wmean(red[asks], w[asks]),
            "cut_enough_when_short": _wmean((need <= red + 1e-9)[short], w[short]),
            "cut_enough_all": _wmean(need <= red + 1e-9, w), "asked_without_need": _wmean(asks & ~short, w),
            "needed_cut_median_when_short": _wquantile(need[short], w[short], 0.5)}
    out["no_purchase"] = pol(np.zeros(len(r)), r[f"{R}_def_none"], np.zeros(len(r), bool))
    out["wait_and_buy_on_exhaustion"] = pol(r[f"{R}_wait_cost"], r[f"{R}_wait_def_after"], r[f"{R}_wait_cost"].to_numpy() > 0)
    if R == "b":
        out["usual_purchases (historical, behavioral)"] = pol(r.usual_cost, r.b_usual_def_after, r.usual_cost.to_numpy() > 0)
    if low_conf is not None:
        k = f"s{int(POLICY_SAFETY * 100)}"
        fb = ~r[f"{k}_reached"].to_numpy(bool) | low_conf.to_numpy(bool)
        out["product_policy (buy now at 0.8 when confident, else wait)"] = pol(
            np.where(fb, r[f"{R}_wait_cost"], r[f"{k}_cost"]), np.where(fb, r[f"{R}_wait_def_after"], r[f"{R}_{k}_def_after"]),
            np.where(fb, r[f"{R}_wait_cost"] > 0, r[f"{k}_bought"] != "")) | {"share_fallback": _wmean(fb, w)}
    return out


def breakdown(d: pd.DataFrame, methods: dict, ref: str = "btruth") -> pd.DataFrame:
    """Key metrics by horizon, scenario, censoring of the window, balance left and history source."""
    d = d.copy()
    d["horizon"] = pd.cut(d.hours_left, HORIZON_BINS[0], labels=HORIZON_BINS[1], right=False).astype(str)
    d["balance_left_q"] = pd.qcut(d.general_left_share.rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]).astype(str)
    d["window"] = np.where(d.event_ahead, "exhaustion ahead (censored)", "no exhaustion ahead")
    d["history"] = d[f"{mc.BASELINE}_src"].fillna("none")
    keys = ["exhaust_call_accuracy", "time_coverage", "time_width_h_median", "time_mae_h_exhausting",
            "shortage_coverage_when_short", "shortage_mae_mb_when_short"]
    out = []
    for by in ("horizon", "scenario", "window", "balance_left_q", "history"):
        for val, g in d.groupby(by):
            for label, (m, cal) in methods.items():
                g2 = g[g[f"{m}_ok"].fillna(False).astype(bool)]
                if len(g2) == 0:
                    continue
                res = metrics(g2, m, cal, weighted=False, ref=ref)
                out.append({"by": by, "group": val, "rows": len(g2), "method": label, **{k: res.get(k) for k in keys}})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ stages
def _ref_report(ok: pd.DataFrame, recs: pd.DataFrame, sel: dict, ref: str, strategies, stage: str, rec_sims: int,
                model_dir) -> dict:
    """Validation / holdout results against one reference (btruth = behavioral, truth = fixed demand)."""
    chosen, cal, tau = sel["chosen"], sel["calibration"][ref], sel["low_conf_tau"][ref]
    own = ok[ok[f"{mc.BASELINE}_src"] == "own"]
    cold = ok[ok[f"{mc.BASELINE}_src"] == "donors"]
    te = lambda d: np.isfinite(d[f"{ref}_exhaust_h"].to_numpy(float))
    r = {"exhaust_rate_weighted": _wmean(te(ok), ok.weight), "own_history_rows": len(own),
         "own_history": {"weighted_calibrated": {m: metrics(own, m, cal[m], ref=ref) for m in strategies},
                         "weighted_raw": {m: metrics(own, m, ref=ref) for m in (*strategies, "old_rate")},
                         "enriched_calibrated": {m: metrics(own, m, cal[m], weighted=False, ref=ref) for m in strategies},
                         "demand_to_renewal": {m: demand_metrics(own, m, ref) for m in (*strategies, "old_rate")}},
         "own_history_ci95 (customer bootstrap, weighted)": {
             m: with_ci(own, lambda d, m=m: metrics(d, m, cal.get(m), ref=ref)) for m in dict.fromkeys((mc.BASELINE, chosen, "old_rate"))},
         "classifier_vs_reference (own history rows)": with_ci(own, lambda d: {
             "brier": float(brier_score_loss(te(d), d.p_cal, sample_weight=d.weight)),
             "ap": float(average_precision_score(te(d), d.p_cal, sample_weight=d.weight))})}
    if len(cold):
        r["cold_start_rows"] = {"rows": len(cold), "chosen_calibrated": metrics(cold, chosen, cal[chosen], ref=ref),
                                "chosen_raw": metrics(cold, chosen, ref=ref), "old_rate": metrics(cold, "old_rate", ref=ref)}
    lc = low_confidence(ok, chosen, cal[chosen], tau)
    hl, lo, mid, hi, *_ = _bands(ok, chosen, cal[chosen])
    said = mid < hl
    y = np.minimum(ok[f"{ref}_exhaust_h"].to_numpy(float), hl)
    w = ok.weight.to_numpy(float)
    show, hide = said & ~lc, said & lc
    r["low_confidence"] = {
        "tau": tau, "share_low_confidence": _wmean(lc, w), "share_dates_shown_of_said": _wmean(show[said], w[said]),
        "share_dates_shown_of_all_rows": _wmean(show, w),
        "shown_dates_median_err_h": _wquantile(np.abs(mid - y)[show], w[show], 0.5),
        "shown_dates_mae_h": _wmean(np.abs(mid - y)[show], w[show]),
        "hidden_dates_median_err_h": _wquantile(np.abs(mid - y)[hide], w[hide], 0.5)}
    methods = {mc.BASELINE: (mc.BASELINE, cal[mc.BASELINE]), "old_rate": ("old_rate", None)}
    if chosen != mc.BASELINE:
        methods[f"{chosen} (chosen)"] = (chosen, cal[chosen])
    breakdown(ok, methods, ref).to_csv(model_dir / f"forecast_{stage}_breakdown_{ref}.csv", index=False)
    if len(recs):
        R = {"btruth": "b", "truth": "f"}[ref]
        lc_r = recs.merge(ok[["customer_id", "t"]].assign(lc=lc), on=["customer_id", "t"], how="left").lc.fillna(True)
        r["recommendation"] = rec_summary(recs, R, lc_r)
        r["recommendation"]["note"] = (
            "random rows of the sample (not chosen by the truth); every rate over all of them; "
            f"paths = {chosen} ({rec_sims} per row); oracle = same action set (none, 1-2 add-ons now) knowing "
            "the future under the same reference; regret = policy spend - oracle spend")
        flagged = (recs.p_cal >= 0.5).to_numpy()
        if flagged.any():
            r["recommendation_rows_with_classifier_p>=0.5"] = rec_summary(recs[flagged], R, lc_r[flagged])
    return r


def run_stage(name: str, stage: str, n_rows: int, n_sims: int, rec_sims: int, n_rec: int, workers: int) -> dict:
    model_dir = OUTPUT_DIR / name / "model"
    sel_file = model_dir / "forecast_selection.json"
    if stage == "select":
        strategies, chosen, n_rec, sel = STRATEGIES, None, 0, None
    else:
        sel = json.loads(sel_file.read_text())
        chosen = sel["chosen"]
        strategies = STRATEGIES if stage == "validation" else tuple(dict.fromkeys((mc.BASELINE, chosen)))
    t0 = time.time()
    df, recs = simulate(name, stage, n_rows, n_sims, rec_sims, n_rec, strategies, chosen, workers=workers)
    df.to_parquet(model_dir / f"forecast_{stage}_rows.parquet", index=False)
    if len(recs):
        recs.to_parquet(model_dir / f"forecast_{stage}_recs.parquet", index=False)
    s = {"stage": stage, "customers_role": STAGES[stage], "rows": len(df), "customers": int(df.customer_id.nunique()),
         "seconds": round(time.time() - t0),
         "share_cold_start (own history < 3 days), enriched": float((df.own_days < mc.MIN_VALID_DAYS).mean()),
         "share_cold_start, weighted": _wmean(df.own_days < mc.MIN_VALID_DAYS, df.weight),
         "share_with_pending_periods": float((df.n_pending > 0).mean()),
         "share_no_forecast_at_all": float(1 - df[f"{mc.BASELINE}_ok"].mean()),
         **{f"{ref}_exhaust_rate_enriched": float(np.isfinite(df[f"{ref}_exhaust_h"]).mean()) for ref in REFS},
         **{f"{ref}_exhaust_rate_weighted": _wmean(np.isfinite(df[f"{ref}_exhaust_h"]), df.weight) for ref in REFS},
         "references": "btruth = behavioral (primary); truth = fixed demand (previous round)"}
    ok = df[df[f"{mc.BASELINE}_ok"].fillna(False).astype(bool)].reset_index(drop=True)
    own = ok[ok[f"{mc.BASELINE}_src"] == "own"]
    if stage == "select":
        chosen_by, tabs, cal, tau, grids = {}, {}, {}, {}, {}
        for ref in REFS:
            chosen_by[ref], tabs[ref] = select_strategy(ok, ref)
        chosen = chosen_by["btruth"]
        for ref in REFS:
            cal[ref] = {m: calibrate(ok, m, ref) for m in STRATEGIES}
            tau[ref], grids[ref] = low_conf_tau(ok, chosen, cal[ref][chosen], ref)
        sel = {"chosen": chosen, "chosen_if_fixed_reference": chosen_by["truth"], "calibration": cal, "low_conf_tau": tau,
               "selected_on": "select stage (train customers), behavioral reference",
               "rule": "mean rank of Brier, date MAE (exhausting), shortage pinball on own-history rows; ties -> window28"}
        sel_file.write_text(json.dumps(sel, indent=2))
        s |= {"selection": sel, "regimes_adaptive": own.adaptive_regime.value_counts(normalize=True).round(3).to_dict(),
              "by_reference": {ref: {"ranking_own_history (weighted, raw bands)": tabs[ref].round(4).to_dict(orient="index"),
                                     "low_conf_grid": grids[ref].round(3).to_dict(orient="records"),
                                     "calibrated_own_history": {m: metrics(own, m, cal[ref][m], ref=ref)
                                                                for m in dict.fromkeys((mc.BASELINE, chosen))}}
                               for ref in REFS}}
    else:
        s["note"] = ("raw = P10-P90 of the paths; calibrated = margins learned on the select stage. weighted = "
                     "population estimate; enriched = sample as drawn. own history = rows with >= 3 own days.")
        s["by_reference"] = {ref: _ref_report(ok, recs, sel, ref, strategies, stage, rec_sims, model_dir) for ref in REFS}
    (model_dir / f"forecast_{stage}.json").write_text(json.dumps(s, indent=2, default=float))
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    parser.add_argument("--stage", choices=list(STAGES), required=True)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--rec-sims", type=int, default=100)
    parser.add_argument("--rec", type=int, default=600, help="snapshots for the recommendation check")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    s = run_stage(args.name, args.stage, args.rows, args.sims, args.rec_sims, args.rec, args.workers)
    print(json.dumps(s, indent=2, default=float))


if __name__ == "__main__":
    main()

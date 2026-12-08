"""P2.1, part 1: is the observed / no-future-purchase agreement of P2 structural?

    uv run python -m takfi.evaluation.p21_verify --name n10000

Checks, with every denominator:
1. Generator: is any add-on bought BEFORE the first time the balance actually reached 0 (or the
   first deficit) of its cycle? (truth tables, simulation only)
2. Reference rows (2,000; mature 1,930): observed first exhaustion (T_obs, records) vs the
   behavioural replay without future purchases (btruth): yes/no agreement and exact time, split by
   whether the customer actually bought an add-on between t and renewal.
3. Event definition: labels.py and the Monte Carlo use the same rule (general at 0, or social at 0
   only for plans without fallback); the share of rows where the social part matters.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from takfi.generator.run import OUTPUT_DIR
from takfi.models.dataset import load_dev_run
from takfi.models.p1 import load_p1_table


def p21_dir(name: str):
    d = OUTPUT_DIR / name / "p21"
    d.mkdir(exist_ok=True)
    return d


def purchases_before_exhaustion(purchases: pd.DataFrame, truth_periods: pd.DataFrame, truth_cycles: pd.DataFrame) -> dict:
    """Purchases bought before the cycle's first true zero general balance and before its first deficit."""
    tp = truth_periods[["customer_id", "cycle_index", "period_start", "period_end", "general_balance_mb"]]
    first_zero = tp[tp.general_balance_mb == 0].groupby(["customer_id", "cycle_index"]).period_end.min().rename("first_zero_end")
    p = purchases.join(first_zero, on=["customer_id", "cycle_index"]).merge(
        truth_cycles[["customer_id", "cycle_index", "first_deficit_at"]], on=["customer_id", "cycle_index"], how="left")
    trigger = pd.concat([p.first_zero_end, p.first_deficit_at + pd.Timedelta(hours=6)], axis=1).min(axis=1)
    before = trigger.isna() | (p.purchased_at < trigger)
    return {"purchases": len(p), "cycles_with_purchase": int(p[["customer_id", "cycle_index"]].drop_duplicates().shape[0]),
            "bought_before_first_zero_or_deficit": int(before.sum()),
            "rule": "generator: a purchase is drawn only after a period that ends with general balance 0 or a deficit"}


def agreement(name: str) -> dict:
    run = load_dev_run(name)
    ref = pd.read_parquet(OUTPUT_DIR / name / "model" / "forecast_validation_rows.parquet",
                          columns=["customer_id", "t", "weight", "hours_left", "btruth_exhaust_h", "truth_exhaust_h"])
    tg = pd.read_parquet(OUTPUT_DIR / name / "p2" / "targets.parquet", columns=["customer_id", "t", "T_obs"])
    tab = load_p1_table(name, ["customer_id", "t", "role", "cycle_index", "label_mature", "social_fallback", "social_unlimited"]).drop(columns="role")
    d = ref.merge(tg, on=["customer_id", "t"], how="left").merge(tab, on=["customer_id", "t"], how="left")
    cyc = run["billing_cycles"].set_index(["customer_id", "cycle_index"]).renewal_date
    d["renewal"] = cyc.reindex(pd.MultiIndex.from_frame(d[["customer_id", "cycle_index"]])).to_numpy()
    pur = run["addon_purchases"]
    m = d[["customer_id", "t", "renewal"]].reset_index().merge(pur[["customer_id", "purchased_at"]], on="customer_id")
    fut = m[(m.purchased_at >= m.t) & (m.purchased_at < m.renewal)].groupby("index").size()
    d["future_purchases"] = fut.reindex(d.index).fillna(0).astype(int)
    hl = d.hours_left.to_numpy(float)
    obs = np.isfinite(d.T_obs) & (d.T_obs < hl)
    beh = np.isfinite(d.btruth_exhaust_h)
    fix = np.isfinite(d.truth_exhaust_h)
    out = {}
    for label, sub in {"all 2000": np.ones(len(d), bool), "mature (evaluation rows)": d.label_mature.to_numpy(bool)}.items():
        res = {}
        for grp, g in {"all": np.ones(len(d), bool), "with a future purchase": d.future_purchases.to_numpy() > 0,
                       "without": d.future_purchases.to_numpy() == 0}.items():
            s = sub & g
            both = s & obs & beh
            diff = (d.T_obs - d.btruth_exhaust_h).to_numpy()[both]
            res[grp] = {"rows": int(s.sum()), "observed_exhausts": int((s & obs).sum()), "replay_exhausts": int((s & beh).sum()),
                        "yes_no_agree": int((s & (obs == beh)).sum()),
                        "exact_time_agree_of_both": [int((diff == 0).sum()), int(both.sum())],
                        "observed_later_by_h (detection delay)": {"median": float(np.median(diff)) if len(diff) else None,
                                                                    "max": float(diff.max()) if len(diff) else None,
                                                                    "earlier_count": int((diff < 0).sum())},
                        "fixed_demand_truth_agrees": int((s & (obs == fix)).sum())}
        out[label] = res
    unl = d.social_unlimited.fillna(False).astype(bool)
    out["social_counts_rows (no fallback, limited social)"] = int((~d.social_fallback.fillna(True).astype(bool) & ~unl).sum())
    out["why"] = ("The replay without future purchases re-runs the generator's own rule (same intent, same rationing, "
                  "same engine) from the exact wallet at t, and the generator only buys after the balance hits 0, so "
                  "the path up to the first exhaustion is identical BY CONSTRUCTION. The agreement measures detection "
                  "delay, not robustness to purchases made before running out (which this generator never produces).")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run = load_dev_run(args.name)
    res = {"generator_purchases": purchases_before_exhaustion(run["addon_purchases"], run["truth_periods"], run["truth_cycles"]),
           "reference_rows": agreement(args.name)}
    (p21_dir(args.name) / "verify.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()

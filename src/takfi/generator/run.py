"""Phase 2 generator: synthetic customers run through the real rules engine.

    uv run python -m takfi.generator.run                      # 100 customers, seed 42 -> data/generated/default
    uv run python -m takfi.generator.run --name summer --start-date 2027-06-06

observed/ is what a model may read (only rows with record_available_at <= t).
truth/ is simulation_truth: hidden demand, planted changes, real deficits. Evaluation only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from takfi import catalog
from takfi.generator.changes import plan_changes
from takfi.generator.config import ROOT, load_config
from takfi.generator.demand import intent
from takfi.generator.observation import observe
from takfi.generator.profiles import allocate_scenarios, sample_profile
from takfi.generator.simulate import simulate_customer

OUTPUT_DIR = ROOT / "data" / "generated"
OBSERVED = ("customers", "subscriptions", "billing_cycles", "usage_records", "addon_purchases",
            "allowance_grants", "allowance_debits")
# columns that must never appear in a model-facing table
FORBIDDEN_IN_OBSERVED = {
    "scenario", "scenario_type", "actual_depletion_date", "first_deficit_at", "planned_change_duration",
    "planned_duration_days", "planned_end_at", "end_day", "future_usage", "is_permanent_change",
    "is_permanent", "purchase_with_alert", "future_customer_response", "general_demand_mb",
    "social_demand_mb", "general_intent_mb", "social_intent_mb", "general_deficit_mb",
    "social_deficit_mb", "deficit_mb", "had_deficit", "pace", "level_general_mb", "cv",
}


CHUNK = 250  # customers per batch: keeps memory flat at 10,000 customers


def generate(cfg: dict) -> dict[str, pd.DataFrame]:
    catalogs = catalog.load_all(rule_overrides=cfg.get("rule_overrides"))
    root = np.random.SeedSequence(cfg["seed"])
    assign_seed, *customer_seeds = root.spawn(cfg["n_customers"] + 1)
    scenarios = allocate_scenarios(cfg["scenarios"], cfg["n_customers"], np.random.default_rng(assign_seed))

    names = (*OBSERVED, "truth_periods", "truth_changes", "truth_cycles", "truth_profiles", "truth_shared_events")
    rows = {k: [] for k in names}
    frames = {k: [] for k in names}

    def flush() -> None:
        for k in names:
            if rows[k]:
                frames[k].append(pd.DataFrame(rows[k]))
                rows[k] = []

    for n, (scenario, seed) in enumerate(zip(scenarios, customer_seeds)):
        if n and n % CHUNK == 0:
            flush()
        # separate streams: changing the reporting rates does not change the demand
        rng_profile, rng_demand, rng_obs = (np.random.default_rng(s) for s in seed.spawn(3))
        cid = f"C{n + 1:05d}"
        profile = sample_profile(cid, scenario, cfg, catalogs, rng_profile)
        changes = plan_changes(profile, cfg["scenarios"], cfg["cycles"], rng_profile)
        wanted = intent(profile, changes, cfg, rng_demand)
        sim = simulate_customer(profile, wanted, catalogs[profile["operator"]], cfg, rng_demand)
        records = observe(sim["periods"], profile, cfg, rng_obs)

        rows["customers"].append({"customer_id": cid, "operator": profile["operator"],
                                  "subscription_type": "prepaid",
                                  "tenure_days_at_start": profile["tenure_days_at_start"]})
        rows["subscriptions"].append({"subscription_id": f"S{n + 1:05d}", "customer_id": cid,
                                      "plan_id": profile["plan_id"], "start_date": profile["start"]})
        rows["billing_cycles"] += [{k: c[k] for k in ("customer_id", "cycle_index", "cycle_start", "renewal_date")}
                                   for c in sim["cycles"]]
        rows["usage_records"] += records
        rows["addon_purchases"] += sim["purchases"]
        rows["allowance_grants"] += sim["grants"]
        available = {r["period_start"]: r["record_available_at"] for r in records}
        rows["allowance_debits"] += [{**d, "record_available_at": available[d["period_start"]]}
                                     for d in sim["debits"]]
        rows["truth_periods"] += sim["periods"]
        rows["truth_cycles"] += [{**c, "scenario": scenario} for c in sim["cycles"]]
        rows["truth_shared_events"] += [{"customer_id": cid, **e} for e in wanted["shared_events"]]
        for ch in changes:
            start = profile["start"] + pd.Timedelta(days=ch["start_day"])
            end = None if ch["end_day"] is None else profile["start"] + pd.Timedelta(days=ch["end_day"])
            rows["truth_changes"].append({
                "customer_id": cid, **{k: v for k, v in ch.items() if k != "weekdays"},
                "weekdays": None if ch["weekdays"] is None else ",".join(map(str, ch["weekdays"])),
                "start_at": start, "planned_end_at": end, "is_permanent": end is None,
                "planned_duration_days": None if end is None else ch["end_day"] - ch["start_day"]})
        flat = {k: (json.dumps(v) if isinstance(v, list) or v is None and k in ("offline", "new_customer_ramp") else v)
                for k, v in profile.items()}
        rows["truth_profiles"].append(flat)

    flush()
    tables = {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in frames.items()}
    for name in ("usage_records", "allowance_debits"):
        tables[name]["record_available_at"] = pd.to_datetime(tables[name]["record_available_at"])
    for col in ("general_used_mb", "social_used_mb", "general_balance_mb", "social_balance_mb"):
        tables["usage_records"][col] = tables["usage_records"][col].astype("Int64")
    for name, col in (("truth_periods", "social_balance_mb"), ("truth_cycles", "social_quota_mb"),
                      ("allowance_grants", "initial_mb")):
        tables[name][col] = tables[name][col].astype("Int64")
    for col in ("first_deficit_at", "general_depleted_at", "social_depleted_at"):
        tables["truth_cycles"][col] = pd.to_datetime(tables["truth_cycles"][col])
    for col in ("planned_end_at", "start_at"):
        tables["truth_changes"][col] = pd.to_datetime(tables["truth_changes"][col])
    return tables


def write(tables: dict[str, pd.DataFrame], cfg: dict, name: str) -> Path:
    out = OUTPUT_DIR / name
    for sub in ("observed", "truth"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for table, df in tables.items():
        sub = "observed" if table in OBSERVED else "truth"
        df.to_parquet(out / sub / f"{table.removeprefix('truth_')}.parquet", index=False)
    meta = {"seed": cfg["seed"], "n_customers": cfg["n_customers"], "cycles": cfg["cycles"],
            "start_date": cfg["start_date"].isoformat(), "rows": {k: len(v) for k, v in tables.items()},
            "rule_overrides": cfg.get("rule_overrides") or {}}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, dest="n_customers")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start-date", dest="start_date")
    parser.add_argument("--name", default="default")
    parser.add_argument("--no-fallback", action="store_true", help="sensitivity: social never falls back to general")
    parser.add_argument("--addons-first", action="store_true", help="sensitivity: add-ons are used before the plan")
    args = parser.parse_args()
    overrides = {}
    if args.no_fallback:
        overrides["social_fallback_to_general"] = False
    if args.addons_first:
        overrides["plan_before_addons"] = False
    cfg = load_config(n_customers=args.n_customers, seed=args.seed, start_date=args.start_date,
                      rule_overrides=overrides or None)
    tables = generate(cfg)
    out = write(tables, cfg, args.name)
    print(f"{cfg['n_customers']} customers x {cfg['cycles']} cycles -> {out}")
    for k, v in tables.items():
        print(f"  {k:<22}{len(v):>8} rows")


if __name__ == "__main__":
    main()

"""Business impact simulator: declared assumptions (configs/business.yaml) x measured effects.

    uv run python -m takfi.business.impact                  # the three scenarios + sensitivity

Measured (simulation, validation stage, behavioral reference; forecast_eval): per customer-cycle,
for the product's policy and for the customers' own purchases (baseline):
- covered_all: share of cycles with no shortage until renewal
- mean_spend_sar: add-on spend
- unneeded_purchase_share_of_rows: purchases that were not needed
Assumed (business.yaml): follow rate, support contact chance and cost, add-on margin, goodwill cost.
Per cycle and follower: shortages avoided = covered_all(policy) - covered_all(baseline);
extra add-on revenue = spend(policy) - spend(baseline); unneeded purchases = share(policy).
This is NOT a causal estimate: synthetic data, assumed behaviour.
"""
import argparse
import json
import sys

import yaml

from takfi.generator.config import CONFIG_DIR, ROOT


def load() -> tuple[dict, dict]:
    cfg = yaml.safe_load((CONFIG_DIR / "business.yaml").read_text(encoding="utf-8"))
    rec = json.loads((ROOT / cfg["source"]).read_text())["by_reference"]["btruth"]["recommendation"]
    return cfg, rec


def effects(rec: dict, policy: str, baseline: str) -> dict:
    p, b = rec[policy], rec[baseline]
    return {"shortage_cycles_avoided": p["covered_all"] - b["covered_all"],
            "extra_spend_sar": p["mean_spend_sar"] - b["mean_spend_sar"],
            "unneeded_purchases": p["unneeded_purchase_share_of_rows"],
            "short_without_buying": rec["short_without_buying"],
            "policy_covered_all": p["covered_all"], "baseline_covered_all": b["covered_all"],
            "rows": rec["rows"], "customers": rec["customers"]}


def impact(e: dict, a: dict, subscribers: int, cycles: int) -> dict:
    """Yearly figures for `subscribers`, from per-cycle effects e and assumptions a."""
    n = subscribers * cycles * a["follow_rate"]          # customer-cycles acting on the recommendation
    shortages = e["shortage_cycles_avoided"] * n
    contacts = shortages * a["p_contact_when_short"]
    support = contacts * a["contact_cost_sar"]
    revenue = e["extra_spend_sar"] * n
    margin = revenue * a["addon_margin"]
    goodwill = e["unneeded_purchases"] * n * a["goodwill_cost_per_unneeded_sar"]
    return {"customer_cycles_following": round(n), "shortages_avoided": round(shortages),
            "support_contacts_avoided": round(contacts), "support_savings_sar": round(support),
            "extra_addon_revenue_sar": round(revenue), "extra_addon_margin_sar": round(margin),
            "unneeded_purchases": round(e["unneeded_purchases"] * n), "goodwill_cost_sar": round(goodwill),
            "net_sar": round(support + margin - goodwill)}


def sensitivity(e: dict, base: dict, subscribers: int, cycles: int) -> list[dict]:
    """Net impact when one assumption moves to its conservative / optimistic value (others: medium)."""
    cfg, _ = load()
    out = []
    for k in base:
        row = {"assumption": k, "medium": base[k]}
        for s in ("conservative", "optimistic"):
            a = dict(base, **{k: cfg["scenarios"][s][k]})
            row[s] = cfg["scenarios"][s][k]
            row[f"net_{s}"] = impact(e, a, subscribers, cycles)["net_sar"]
        out.append(row)
    return out


def compute(scenario: str = "medium", overrides: dict | None = None) -> dict:
    cfg, rec = load()
    if scenario not in cfg["scenarios"]:
        raise KeyError(scenario)
    a = dict(cfg["scenarios"][scenario], **(overrides or {}))
    e = effects(rec, cfg["policy"], cfg["baseline"])
    subs, cyc = cfg["subscribers"], cfg["cycles_per_year"]
    return {"scenario": scenario, "assumptions": a, "subscribers": subs, "cycles_per_year": cyc,
            "measured_effects_per_cycle": e, "yearly": impact(e, a, subs, cyc),
            "all_scenarios": {s: impact(e, v, subs, cyc)["net_sar"] for s, v in cfg["scenarios"].items()},
            "sensitivity": sensitivity(e, cfg["scenarios"]["medium"], subs, cyc),
            "note": "افتراضات معلنة × آثار مقاسة على بيانات اصطناعية. ليست أثرًا سببيًا ولا توقعًا ماليًا."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="medium")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(compute(args.scenario), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

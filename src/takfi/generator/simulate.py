"""Run one customer through the rules engine, period by period.

intent -> rationing (the customer reacts to the balance they see) -> demand -> Wallet.consume
-> served usage, balances, deficit. Add-on purchases go through Wallet.add_addon.
No balance is computed here: every number comes from the engine.
"""
from datetime import timedelta

import numpy as np

from takfi.catalog import UNLIMITED_MB, Catalog
from takfi.engine import GENERAL, SOCIAL, Wallet

PERIOD = timedelta(hours=6)


def choose_addon(cat: Catalog, need_mb: float):
    """Baseline purchase without any recommendation: cheapest add-on that looks big enough."""
    candidates = [a for a in cat.addons.values() if a.general_gb]
    big_enough = [a for a in candidates if a.general_mb >= need_mb]
    if big_enough:
        return min(big_enough, key=lambda a: (a.price_halala, a.validity_days))
    return max(candidates, key=lambda a: (a.general_mb, -a.price_halala))


def _finite(mb: int) -> int | None:
    return None if mb >= UNLIMITED_MB // 2 else mb


def simulate_customer(profile: dict, wanted: dict, cat: Catalog, cfg: dict, rng: np.random.Generator) -> dict:
    plan = cat.plans[profile["plan_id"]]
    cid = profile["customer_id"]
    social_unlimited = plan.social_gb is None
    level = profile["level_general_mb"] + (0 if social_unlimited else profile["level_social_mb"])
    max_buys = cfg["customer"]["max_purchases_per_cycle"]

    wallet = Wallet()
    out = {k: [] for k in ("periods", "debits", "grants", "purchases", "cycles")}
    known: dict[str, str] = {}  # grant_id -> kind

    def register(cycle_index: int) -> None:
        for g in wallet.grants:
            if g.grant_id not in known:
                known[g.grant_id] = g.kind
                out["grants"].append({
                    "customer_id": cid, "grant_id": f"{cid}-{g.grant_id}", "cycle_index": cycle_index,
                    "source": g.source, "kind": g.kind, "initial_mb": _finite(g.remaining_mb),
                    "starts_at": g.starts_at, "expires_at": g.expires_at})

    for c in range(cfg["cycles"]):
        cycle_start = profile["start"] + timedelta(days=c * plan.cycle_days)
        renewal = wallet.start_cycle(plan, cycle_start)
        register(c + 1)
        buys, last_check_day = 0, -1
        depleted = {GENERAL: None, SOCIAL: None}
        totals = dict.fromkeys(("gd", "sd", "gs", "ss"), 0)
        for d in range(plan.cycle_days):
            day = c * plan.cycle_days + d
            for i in range(4):
                t = cycle_start + timedelta(days=d) + i * PERIOD
                days_left = (renewal - t).total_seconds() / 86400
                available = wallet.balance_mb(GENERAL, t) + (0 if social_unlimited else wallet.balance_mb(SOCIAL, t))
                ratio = available / (level * days_left) if level > 0 else np.inf
                cut = 1 - profile["rationing"] * max(0.0, 1 - ratio)  # balance-dependent behaviour
                ig, is_ = wanted["general"][day, i], wanted["social"][day, i]
                dg = int(round(ig * cut))
                ds = int(round(is_ * (1 if social_unlimited else cut)))
                r = wallet.consume(t, dg, ds)
                for kind, bal in ((GENERAL, r.general_balance_mb), (SOCIAL, r.social_balance_mb)):
                    if bal == 0 and depleted[kind] is None:
                        depleted[kind] = t
                for key, mb in zip(totals, (dg, ds, r.general_served_mb, r.social_served_mb)):
                    totals[key] += mb
                out["periods"].append({
                    "customer_id": cid, "cycle_index": c + 1, "period_start": t, "period_end": t + PERIOD,
                    "day_index": day, "general_intent_mb": int(round(ig)), "social_intent_mb": int(round(is_)),
                    "general_demand_mb": dg, "social_demand_mb": ds,
                    "general_served_mb": r.general_served_mb, "social_served_mb": r.social_served_mb,
                    "general_deficit_mb": r.general_deficit_mb, "social_deficit_mb": r.social_deficit_mb,
                    "general_balance_mb": r.general_balance_mb, "social_balance_mb": _finite(r.social_balance_mb),
                    "zero_day": bool(wanted["zero_day"][day]), "outlier_day": bool(wanted["outlier_day"][day]),
                    "calendar_event": wanted["calendar_event"][day]})
                for seq, debit in enumerate(r.debits):
                    out["debits"].append({
                        "customer_id": cid, "period_start": t, "seq": seq, "grant_id": f"{cid}-{debit.grant_id}",
                        "grant_kind": known[debit.grant_id], "usage_kind": debit.usage_kind, "mb": debit.mb})

                # baseline add-on purchase (no recommendation), once a day at most, after running out
                t_next = t + PERIOD
                if ((r.general_balance_mb == 0 or r.deficit_mb > 0) and buys < max_buys
                        and day != last_check_day and t_next < renewal):
                    last_check_day = day
                    if rng.random() < profile["purchase_propensity"]:
                        need = level * (renewal - t_next).total_seconds() / 86400 * rng.uniform(0.6, 1.4)
                        addon = choose_addon(cat, need)
                        expires = wallet.add_addon(addon, t_next)
                        register(c + 1)
                        buys += 1
                        out["purchases"].append({
                            "customer_id": cid, "cycle_index": c + 1, "addon_id": addon.addon_id,
                            "purchased_at": t_next, "expires_at": expires, "price_halala": addon.price_halala})
        out["cycles"].append({
            "customer_id": cid, "cycle_index": c + 1, "plan_id": plan.plan_id,
            "cycle_start": cycle_start, "renewal_date": renewal,
            "general_quota_mb": plan.general_mb, "social_quota_mb": _finite(plan.social_mb),
            "general_demand_mb": totals["gd"], "social_demand_mb": totals["sd"],
            "general_served_mb": totals["gs"], "social_served_mb": totals["ss"],
            "deficit_mb": totals["gd"] + totals["sd"] - totals["gs"] - totals["ss"],
            "had_deficit": wallet.first_deficit_at is not None,
            "first_deficit_at": wallet.first_deficit_at,
            "general_depleted_at": depleted[GENERAL], "social_depleted_at": depleted[SOCIAL],
            "addons_bought": buys})
    return out

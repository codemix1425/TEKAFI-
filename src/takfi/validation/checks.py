"""Integrity checks on generated tables. Each check returns a list of violations (empty = pass)."""
from collections import defaultdict

import pandas as pd

from takfi import catalog
from takfi.generator.run import FORBIDDEN_IN_OBSERVED, OBSERVED

PERIOD = pd.Timedelta(hours=6)


def _sample(df: pd.DataFrame, n: int = 3) -> list[str]:
    return [str(r) for r in df.head(n).to_dict("records")]


def no_negative_balances(t: dict) -> list[str]:
    bad = []
    for name, cols in (("truth_periods", ("general_balance_mb", "social_balance_mb")),
                       ("usage_records", ("general_balance_mb", "social_balance_mb", "general_used_mb", "social_used_mb"))):
        df = t[name]
        for col in cols:
            neg = df[df[col].fillna(0) < 0]
            bad += [f"{name}.{col} < 0: {x}" for x in _sample(neg)]
    return bad


def served_within_demand(t: dict) -> list[str]:
    p = t["truth_periods"]
    bad = []
    for kind in ("general", "social"):
        served, demand, deficit = p[f"{kind}_served_mb"], p[f"{kind}_demand_mb"], p[f"{kind}_deficit_mb"]
        bad += [f"{kind} served > demand: {x}" for x in _sample(p[served > demand])]
        bad += [f"{kind} served < 0: {x}" for x in _sample(p[served < 0])]
        bad += [f"{kind} deficit != demand - served: {x}" for x in _sample(p[deficit != demand - served])]
    return bad


def debits_follow_plan_rules(t: dict, rule_overrides: dict | None = None) -> list[str]:
    """Replay every debit against the grants table: kind, validity, order, balance.
    rule_overrides: the same overrides the run was generated with (manifest.json)."""
    cats = catalog.load_all(rule_overrides=rule_overrides)
    subs = t["subscriptions"].merge(t["customers"], on="customer_id").set_index("customer_id")
    grants = t["allowance_grants"].set_index("grant_id")
    periods = t["truth_periods"].set_index(["customer_id", "period_start"])
    bad = []

    sums = t["allowance_debits"].groupby(["customer_id", "period_start", "usage_kind"])["mb"].sum()
    for kind in ("general", "social"):
        served = periods[f"{kind}_served_mb"]
        got = sums.xs(kind, level="usage_kind").reindex(served.index, fill_value=0)
        bad += [f"debits({kind}) != served at {i}" for i in served.index[got != served][:3]]

    remaining = {gid: (None if pd.isna(row.initial_mb) else int(row.initial_mb)) for gid, row in grants.iterrows()}
    by_customer = defaultdict(list)
    for d in t["allowance_debits"].sort_values(["customer_id", "period_start", "seq"]).itertuples(index=False):
        by_customer[d.customer_id].append(d)
    for cid, debits in by_customer.items():
        plan = cats[subs.at[cid, "operator"]].plans[subs.at[cid, "plan_id"]]
        own = grants[grants.customer_id == cid]
        for d in debits:
            g = grants.loc[d.grant_id]
            where = f"{cid} {d.period_start} {d.grant_id}"
            if g.customer_id != cid:
                bad.append(f"debit from another customer's grant: {where}")
            if not (g.starts_at <= d.period_start < g.expires_at):
                bad.append(f"debit from inactive grant: {where}")
            if d.usage_kind == "general" and g.kind != "general":
                bad.append(f"general usage paid by social grant: {where}")
            if d.usage_kind == "social" and g.kind == "general":
                if not plan.social_fallback_to_general:
                    bad.append(f"social fell back to general without the rule: {where}")
                elif periods.at[(cid, d.period_start), "social_balance_mb"] != 0:
                    bad.append(f"social fell back to general while social balance left: {where}")
            if remaining[d.grant_id] is not None:
                remaining[d.grant_id] -= d.mb
                if remaining[d.grant_id] < 0:
                    bad.append(f"grant overdrawn: {where}")
            if g.source == "addon" and plan.plan_before_addons:  # plan / carry first
                earlier = own[(own.kind == g.kind) & (own.source != "addon")
                              & (own.starts_at <= d.period_start) & (own.expires_at > d.period_start)]
                if any(remaining[e] not in (None, 0) for e in earlier.index):
                    bad.append(f"add-on used before the plan grant was empty: {where}")
            if len(bad) > 20:
                return bad
    return bad


def balances_match_grants(t: dict) -> list[str]:
    """Reported balance after each period == initial - debits of the grants active then."""
    grants = t["allowance_grants"]
    deb = t["allowance_debits"].merge(grants[["grant_id", "kind"]], on="grant_id")
    bad = []
    for cid, p in t["truth_periods"].groupby("customer_id"):
        g = grants[grants.customer_id == cid]
        d = deb[deb.customer_id == cid]
        for row in p.iloc[::7].itertuples(index=False):  # every 7th period keeps this fast
            for kind in ("general", "social"):
                reported = getattr(row, f"{kind}_balance_mb")
                if pd.isna(reported):
                    continue
                active = g[(g.kind == kind) & (g.starts_at <= row.period_start) & (g.expires_at > row.period_start)]
                used = d[d.grant_id.isin(active.grant_id) & (d.period_start <= row.period_start)].mb.sum()
                if int(active.initial_mb.sum()) - int(used) != reported:
                    bad.append(f"{cid} {row.period_start} {kind}: reported {reported}")
    return bad[:20]


def observation_rules(t: dict) -> list[str]:
    u = t["usage_records"]
    p = t["truth_periods"]
    bad = []
    miss = u[u.is_missing]
    if miss[["general_used_mb", "social_used_mb", "general_balance_mb"]].notna().any().any():
        bad.append("a missing record has values")
    if miss.record_available_at.notna().any():
        bad.append("a missing record has an availability time")
    seen = u[~u.is_missing]
    bad += [f"available before the period ended: {x}" for x in _sample(seen[seen.record_available_at < seen.period_end])]
    m = seen.merge(p, on=["customer_id", "period_start"], suffixes=("", "_true"))
    for kind in ("general", "social"):
        diff = m[m[f"{kind}_used_mb"] != m[f"{kind}_served_mb"]]
        bad += [f"observed {kind} usage != engine served: {x}" for x in _sample(diff)]
    if len(u) != len(p):
        bad.append("usage_records and truth_periods differ in length")
    return bad


def time_grid(t: dict) -> list[str]:
    bad = []
    cycles = t["billing_cycles"]
    for cid, p in t["truth_periods"].groupby("customer_id"):
        steps = p.period_start.sort_values().diff().dropna()
        if (steps != PERIOD).any():
            bad.append(f"{cid}: periods are not a continuous 6-hour grid")
        c = cycles[cycles.customer_id == cid]
        if len(c) != 3 or (c.renewal_date.iloc[:-1].values != c.cycle_start.iloc[1:].values).any():
            bad.append(f"{cid}: cycles are not back to back")
    return bad


def no_truth_in_observed(t: dict) -> list[str]:
    return [f"{name}.{col} is truth-only" for name in OBSERVED for col in t[name].columns
            if col in FORBIDDEN_IN_OBSERVED]


ALL = (no_negative_balances, served_within_demand, debits_follow_plan_rules, balances_match_grants,
       observation_rules, time_grid, no_truth_in_observed)


HEAVY = (debits_follow_plan_rules, balances_match_grants, time_grid)


def sample_customers(tables: dict, n: int, seed: int = 0) -> dict:
    """Same tables restricted to n random customers (for the slow replay checks on big runs)."""
    ids = tables["customers"].customer_id.sample(min(n, len(tables["customers"])), random_state=seed)
    keep = set(ids)
    return {k: (df[df.customer_id.isin(keep)] if "customer_id" in df.columns else df) for k, df in tables.items()}


def run_all(tables: dict, heavy_sample: int | None = None, rule_overrides: dict | None = None) -> dict[str, list[str]]:
    """All checks. With heavy_sample, the replay checks run on that many random customers."""
    small = sample_customers(tables, heavy_sample) if heavy_sample else tables
    out = {}
    for check in ALL:
        data = small if check in HEAVY else tables
        out[check.__name__] = (check(data, rule_overrides) if check is debits_follow_plan_rules else check(data))
    return out

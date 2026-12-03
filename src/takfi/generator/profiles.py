"""Customer profiles: plan, usage level, volatility, patterns, reporting quality, purchase habits."""
from datetime import timedelta

import numpy as np

from takfi.catalog import MB_PER_GB


def allocate_scenarios(scen_cfg: dict, n: int, rng: np.random.Generator) -> list[str]:
    """Deterministic quotas from the weights (largest remainder), each >= the minimum, then shuffled."""
    specs = scen_cfg["scenarios"]
    names = list(specs)
    weights = np.array([specs[k]["weight"] for k in names], dtype=float)
    share = weights / weights.sum() * n
    minimum = min(scen_cfg.get("min_customers_per_scenario", 0), n // len(names))
    counts = np.maximum(np.floor(share).astype(int), minimum)
    while counts.sum() < n:
        counts[np.argmax(share - counts)] += 1
    while counts.sum() > n:
        reducible = np.where(counts > minimum, counts, -1)
        counts[np.argmax(reducible)] -= 1
    labels = np.repeat(np.array(names, dtype=object), counts)
    rng.shuffle(labels)
    return [str(x) for x in labels]


def _uniform(rng, bounds) -> float:
    return float(rng.uniform(bounds[0], bounds[1]))


def _weighted(rng, mapping: dict):
    keys = list(mapping)
    p = np.array([mapping[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def sample_profile(customer_id: str, scenario: str, cfg: dict, catalogs: dict, rng: np.random.Generator) -> dict:
    cc = cfg["customer"]
    spec = cfg["scenarios"]["scenarios"][scenario]

    operator = _weighted(rng, cfg["operator_share"])
    pool = dict(cfg["plan_pool"][operator])
    if spec.get("requires") == "finite_social":
        pool = {p: w for p, w in pool.items() if catalogs[operator].plans[p].social_gb}
    plan = catalogs[operator].plans[_weighted(rng, pool)]
    start = cfg["start_date"] + timedelta(days=int(rng.integers(0, cfg["start_jitter_days"] + 1)))

    if "pace" in spec:
        pace = _uniform(rng, spec["pace"])
    else:
        pace = float(np.clip(rng.lognormal(np.log(cc["pace_median"]), cc["pace_sigma"]), *cc["pace_clip"]))
    cv_levels = {float(k): v for k, v in cc["cv_levels"].items()}
    if "cv_max" in spec:
        cv_levels = {k: v for k, v in cv_levels.items() if k <= spec["cv_max"]}
    cv = float(_weighted(rng, cv_levels))

    quota_g = plan.general_gb * MB_PER_GB / plan.cycle_days  # MB/day that exactly uses the quota
    level_g = pace * quota_g
    if scenario == "social_fallback":
        level_g = _uniform(rng, spec["general_pace"]) * quota_g
        level_s = _uniform(rng, spec["social_pace"]) * plan.social_gb * MB_PER_GB / plan.cycle_days
    elif plan.social_gb is None:
        level_s = level_g * _uniform(rng, cc["unlimited_social_ratio"])
    elif plan.social_gb == 0:
        level_s = level_g * _uniform(rng, cc["no_social_quota_ratio"])
    else:
        social_pace = pace * rng.lognormal(0, cc["social_pace_sigma"])
        level_s = social_pace * plan.social_gb * MB_PER_GB / plan.cycle_days

    weekly = np.ones(7)
    weekly[4] = weekly[5] = 1 + _uniform(rng, cc["weekend_lift"])  # Friday, Saturday
    weekly /= weekly.mean()
    intraday = rng.dirichlet(cc["intraday_concentration"] * np.array(cc["intraday_base"]))

    horizon_days = plan.cycle_days * cfg["cycles"]
    offline = None
    if scenario == "zero_days":
        length = int(rng.integers(spec["offline_days"][0], spec["offline_days"][1] + 1))
        offline = [int(rng.integers(1, horizon_days - length)), length]

    seasonal = spec["sensitivity"] if scenario == "seasonal" else cc["seasonal_sensitivity"]
    shared = spec["sensitivity"] if scenario == "shared_event" else cc["shared_sensitivity"]
    return {
        "customer_id": customer_id,
        "scenario": scenario,
        "operator": operator,
        "plan_id": plan.plan_id,
        "cycle_days": plan.cycle_days,
        "start": start,
        "tenure_days_at_start": 0 if scenario == "new_customer" else int(rng.integers(*cc["tenure_days"])),
        "pace": round(pace, 4),
        "level_general_mb": round(level_g, 2),
        "level_social_mb": round(level_s, 2),
        "social_share": round(level_s / (level_g + level_s), 4),
        "cv": cv,
        "noise_family": _weighted(rng, cc["noise_families"]),
        "ar_phi": round(_uniform(rng, cc["ar_phi"]), 3),
        "regime_stay": round(_uniform(rng, cc["regime_stay"]), 3),
        "cross_corr": round(_uniform(rng, cc["cross_corr"]), 3),
        "weekly": [round(float(x), 4) for x in weekly],
        "intraday": [round(float(x), 4) for x in intraday],
        "zero_prob": _uniform(rng, spec["zero_prob"]) if "zero_prob" in spec else cc["zero_prob"],
        "offline": offline,
        "outlier_prob": cc["outlier_prob"],
        "cycle_start_boost": round(_uniform(rng, cc["cycle_start_boost"]), 3),
        "rationing": round(_uniform(rng, cc["rationing"]), 3),
        "purchase_propensity": round(_uniform(rng, spec.get("purchase_propensity", cc["purchase_propensity"])), 3),
        "seasonal_sensitivity": round(_uniform(rng, seasonal), 3),
        "shared_sensitivity": round(_uniform(rng, shared), 3),
        "shared_always": scenario == "shared_event",
        "new_customer_ramp": [round(_uniform(rng, spec["start_level"]), 3),
                              int(rng.integers(spec["ramp_days"][0], spec["ramp_days"][1] + 1))]
        if scenario == "new_customer" else None,
        "p_missing": round(_uniform(rng, spec["p_missing"]), 4) if "p_missing" in spec else cc["p_missing"],
        "p_delay": round(_uniform(rng, spec["p_delay"]), 4) if "p_delay" in spec else cc["p_delay"],
    }

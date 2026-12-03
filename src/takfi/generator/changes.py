"""Planted behaviour changes. They live in simulation_truth only, never in model inputs."""
import numpy as np

MECHANISM = {
    "temporary_spike": "spike", "persistent_increase": "step", "sudden_drop": "step",
    "gradual_increase": "ramp", "allocation_shift": "allocation", "weekly_peak": "weekly",
}
INCREASES = ("temporary_spike", "persistent_increase", "gradual_increase")


def _make(kind: str, start_day: int, scen_cfg: dict, horizon: int, rng, role: str) -> dict:
    spec = scen_cfg["scenarios"][kind]
    targets = scen_cfg["target_probs"]
    keys = list(targets)
    p = np.array([targets[k] for k in keys], float)
    change = {
        "scenario": kind, "role": role, "mechanism": MECHANISM[kind],
        "target": keys[rng.choice(len(keys), p=p / p.sum())],
        "start_day": int(start_day), "end_day": None, "ramp_days": None,
        "magnitude": None, "general_mult": None, "social_mult": None, "weekdays": None,
    }
    if kind == "temporary_spike":
        change["magnitude"] = float(rng.uniform(*spec["magnitude"]))
        change["end_day"] = start_day + int(rng.integers(spec["duration_days"][0], spec["duration_days"][1] + 1))
    elif kind in ("persistent_increase", "sudden_drop"):
        change["magnitude"] = float(rng.uniform(*spec["magnitude"]))
        if rng.random() >= spec["permanent_prob"]:  # uncertain persistence (criterion 31)
            change["end_day"] = start_day + int(rng.integers(spec["duration_days"][0], spec["duration_days"][1] + 1))
    elif kind == "gradual_increase":
        change["magnitude"] = float(rng.uniform(*spec["magnitude"]))
        change["ramp_days"] = int(rng.integers(spec["ramp_days"][0], spec["ramp_days"][1] + 1))
    elif kind == "allocation_shift":
        change["target"] = "both"
        change["general_mult"] = float(rng.uniform(*spec["general_mult"]))
        change["social_mult"] = float(rng.uniform(*spec["social_mult"]))
    elif kind == "weekly_peak":
        change["magnitude"] = float(rng.uniform(*spec["magnitude"]))
        n_days = int(rng.integers(1, 3))
        change["weekdays"] = sorted(int(d) for d in rng.choice([3, 4, 5], size=n_days, replace=False))
        if rng.random() < spec["from_start_prob"]:
            change["start_day"] = 0
    if change["end_day"] is not None:
        change["end_day"] = min(int(change["end_day"]), horizon)
    for key in ("magnitude", "general_mult", "social_mult"):
        if change[key] is not None:
            change[key] = round(change[key], 3)
    return change


def plan_changes(profile: dict, scen_cfg: dict, cycles: int, rng: np.random.Generator) -> list[dict]:
    scenario = profile["scenario"]
    cycle_days = profile["cycle_days"]
    horizon = cycle_days * cycles
    lo, hi = scen_cfg["change_window_days"]
    changes = []
    if scenario in MECHANISM:
        changes.append(_make(scenario, rng.integers(lo, horizon - hi), scen_cfg, horizon, rng, "primary"))
    elif scenario == "multiple_changes":  # several changes inside ONE cycle
        spec = scen_cfg["scenarios"][scenario]
        cycle = int(rng.integers(cycles))
        n = int(rng.integers(spec["n_changes"][0], spec["n_changes"][1] + 1))
        days = np.arange(cycle * cycle_days + 1, (cycle + 1) * cycle_days - 2)
        for start in np.sort(rng.choice(days, n, replace=False)):
            kind = str(rng.choice(spec["mechanisms"]))
            changes.append(_make(kind, start, scen_cfg, horizon, rng, "primary"))
    if scenario not in ("stable", "high_stable") and rng.random() < scen_cfg["secondary_overlay_prob"]:
        kind = str(rng.choice(scen_cfg["secondary_pool"]))
        changes.append(_make(kind, rng.integers(lo, horizon - hi), scen_cfg, horizon, rng, "secondary"))
    for i, change in enumerate(changes):
        change["change_id"] = f"{profile['customer_id']}-ch{i + 1}"
    return changes


def change_multipliers(changes: list[dict], n_days: int, weekdays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily multipliers (general, social) from all planted changes."""
    mg, ms = np.ones(n_days), np.ones(n_days)
    day = np.arange(n_days)
    for c in changes:
        end = n_days if c["end_day"] is None else c["end_day"]
        on = (day >= c["start_day"]) & (day < end)
        if c["mechanism"] == "allocation":
            mg[on] *= c["general_mult"]
            ms[on] *= c["social_mult"]
            continue
        m = np.ones(n_days)
        if c["mechanism"] in ("spike", "step"):
            m[on] = c["magnitude"]
        elif c["mechanism"] == "ramp":
            progress = np.clip((day - c["start_day"] + 1) / c["ramp_days"], 0, 1)
            m[on] = 1 + (c["magnitude"] - 1) * progress[on]
        elif c["mechanism"] == "weekly":
            m[on & np.isin(weekdays, c["weekdays"])] = c["magnitude"]
        if c["target"] in ("both", "general"):
            mg *= m
        if c["target"] in ("both", "social"):
            ms *= m
    return mg, ms

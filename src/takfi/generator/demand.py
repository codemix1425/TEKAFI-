"""Customer intent (MB per 6-hour period) before the plan rules and before balance-driven rationing."""
from datetime import timedelta

import numpy as np

from takfi.generator.changes import change_multipliers


def daily_noise(family: str, cv: float, phi: float, stay: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Mean-one daily noise from three different mechanisms (generator diversity, criterion 36)."""
    if family == "gamma_iid":
        return rng.gamma(1 / cv**2, cv**2, n)
    if family == "lognormal_ar1":
        s = np.sqrt(np.log1p(cv**2))
        z = rng.standard_normal(n)
        x = np.empty(n)
        x[0] = z[0]
        for t in range(1, n):
            x[t] = phi * x[t - 1] + np.sqrt(1 - phi**2) * z[t]
        return np.exp(s * x - s**2 / 2)
    if family == "markov_regime":  # high / low days that persist
        amp = min(cv, 0.9)
        state = np.empty(n, dtype=bool)
        state[0] = rng.random() < 0.5
        flips = rng.random(n) > stay
        for t in range(1, n):
            state[t] = state[t - 1] ^ flips[t]
        jitter = rng.lognormal(-0.15**2 / 2, 0.15, n)
        return np.where(state, 1 + amp, 1 - amp) * jitter
    raise ValueError(family)


def intent(profile: dict, changes: list[dict], cfg: dict, rng: np.random.Generator) -> dict:
    cc = cfg["customer"]
    cycle_days = profile["cycle_days"]
    n = cycle_days * cfg["cycles"]
    dates = [profile["start"] + timedelta(days=d) for d in range(n)]
    weekdays = np.array([d.weekday() for d in dates])

    args = (profile["noise_family"], profile["cv"], profile["ar_phi"], profile["regime_stay"])
    noise_g = daily_noise(*args, n, rng)
    w = profile["cross_corr"]
    noise_s = w * noise_g + (1 - w) * daily_noise(*args, n, rng)

    weekly = np.array(profile["weekly"])[weekdays]
    change_g, change_s = change_multipliers(changes, n, weekdays)

    event_g, event_s = np.ones(n), np.ones(n)
    night_shift = np.zeros(n)
    event_names = [""] * n
    sens = profile["seasonal_sensitivity"]
    for ev in cfg["calendar_events"]:
        for d, date in enumerate(dates):
            if ev["start"] <= date <= ev["end"]:
                event_g[d] *= 1 + sens * (ev["level_mult"] - 1)
                event_s[d] *= 1 + sens * (ev["level_mult"] * ev["social_mult"] - 1)
                night_shift[d] = max(night_shift[d], min(1.0, sens) * ev["night_shift"])
                event_names[d] = ev["name"]

    other = np.ones(n)
    day_in_cycle = np.arange(n) % cycle_days
    other[day_in_cycle < 3] *= 1 + profile["cycle_start_boost"]  # billing-cycle seasonality
    outlier = rng.random(n) < profile["outlier_prob"]
    other[outlier] *= rng.uniform(*cc["outlier_mult"], outlier.sum())
    if profile["new_customer_ramp"]:
        level, days = profile["new_customer_ramp"]
        ramp = np.clip(np.arange(n) / days, 0, 1)
        other *= level + (1 - level) * ramp
    zero = rng.random(n) < profile["zero_prob"]
    if profile["offline"]:
        start, length = profile["offline"]
        zero[start:start + length] = True
    other[zero] = 0.0

    g_day = profile["level_general_mb"] * noise_g * weekly * change_g * event_g * other
    s_day = profile["level_social_mb"] * noise_s * weekly * change_s * event_s * other

    base = np.array(profile["intraday"])
    g = np.empty((n, 4))
    s = np.empty((n, 4))
    for d in range(n):
        shape = base.copy()
        if night_shift[d]:
            moved = night_shift[d] * shape[[1, 2]]
            shape[[1, 2]] -= moved
            shape[[0, 3]] += moved.sum() / 2
        g[d] = g_day[d] * rng.dirichlet(cc["period_concentration"] * shape)
        s[d] = s_day[d] * rng.dirichlet(cc["period_concentration"] * shape)

    shared = []
    for ev in cfg["shared_events"]:
        d = (ev["date"] - profile["start"]).days
        if 0 <= d < n and (profile["shared_always"] or rng.random() < ev["share_affected"]):
            k = profile["shared_sensitivity"]
            g[d, ev["period"]] *= 1 + k * (ev["general_mult"] - 1)
            s[d, ev["period"]] *= 1 + k * (ev["social_mult"] - 1)
            shared.append({"event": ev["name"], "day_index": d, "period": ev["period"], "sensitivity": k})

    return {"general": g, "social": s, "dates": dates, "zero_day": zero, "outlier_day": outlier,
            "calendar_event": event_names, "shared_events": shared}

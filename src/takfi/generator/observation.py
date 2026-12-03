"""What the system can see: reporting latency, delays and lost records.

A record carries the period's usage AND the balance after it (as a charging system would).
Both become visible at record_available_at only. A lost record is never visible, so its
values stay empty (not zero): a real zero-usage period is a record that arrived with 0.
"""
from datetime import timedelta

import numpy as np


def observe(periods: list[dict], profile: dict, cfg: dict, rng: np.random.Generator) -> list[dict]:
    cc = cfg["customer"]
    rows = []
    for p in periods:
        missing = bool(rng.random() < profile["p_missing"])
        latency = rng.uniform(*cc["latency_hours"])
        if rng.random() < profile["p_delay"]:
            latency += float(rng.choice(cc["delay_hours"]))
        rows.append({
            "customer_id": p["customer_id"], "cycle_index": p["cycle_index"],
            "period_start": p["period_start"], "period_end": p["period_end"],
            "general_used_mb": None if missing else p["general_served_mb"],
            "social_used_mb": None if missing else p["social_served_mb"],
            "general_balance_mb": None if missing else p["general_balance_mb"],
            "social_balance_mb": None if missing else p["social_balance_mb"],
            "record_available_at": None if missing else p["period_end"] + timedelta(minutes=round(latency * 60)),
            "is_missing": missing,
        })
    return rows

"""Cycle-level early-warning metrics.

A customer gets ONE alert per cycle: the first snapshot where the method says "risk",
counted only before the deficit starts (an alert after it is too late, the cycle counts as missed).
- precision      = alerted cycles that then had a deficit / alerted cycles
- false_alert    = 1 - precision  (target: <= 20%)
- recall_any     = deficit cycles alerted before the deficit / deficit cycles
- recall_24h     = deficit cycles alerted >= 24 hours before the deficit / deficit cycles (target >= 70%)
- lead time      = hours between the alert and the deficit (deficit cycles alerted in time)
"""
import pandas as pd


def cycle_alerts(snaps: pd.DataFrame, alert: pd.Series) -> pd.DataFrame:
    """First alert per cycle, only among snapshots before any deficit."""
    usable = snaps[alert.to_numpy() & ~snaps.already_deficit.to_numpy()]
    first = usable.groupby(["customer_id", "cycle_index"]).t.min().rename("first_alert_at")
    cycles = snaps.groupby(["customer_id", "cycle_index"]).first_deficit_at.first()
    out = pd.concat([cycles, first], axis=1).reset_index()
    out["lead_hours"] = (out.first_deficit_at - out.first_alert_at).dt.total_seconds() / 3600
    return out


def score(snaps: pd.DataFrame, alert: pd.Series) -> dict:
    c = cycle_alerts(snaps, alert)
    had = c.first_deficit_at.notna()
    alerted = c.first_alert_at.notna()
    caught = had & alerted
    caught_24 = caught & (c.lead_hours >= 24)
    return {
        "cycles": len(c),
        "deficit_cycles": int(had.sum()),
        "alerts": int(alerted.sum()),
        "precision": caught.sum() / max(alerted.sum(), 1),
        "false_alert_rate": (alerted & ~had).sum() / max(alerted.sum(), 1),
        "recall_any": caught.sum() / max(had.sum(), 1),
        "recall_24h": caught_24.sum() / max(had.sum(), 1),
        "f1_24h": _f1(caught.sum() / max(alerted.sum(), 1), caught_24.sum() / max(had.sum(), 1)),
        "median_lead_hours": float(c.lead_hours[caught].median()) if caught.any() else float("nan"),
    }


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0

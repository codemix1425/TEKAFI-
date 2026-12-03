"""Cycle-level early-warning metrics.

A customer gets ONE alert per cycle: the first snapshot where the method says "risk",
counted only before the event starts (an alert after it is too late, the cycle counts as missed).
The event is the label's event_at (general allowance exhausted, see labels.py).
- precision      = alerted cycles that then had a deficit / alerted cycles
- false_alert    = 1 - precision  (target: <= 20%)
- recall_any     = deficit cycles alerted before the deficit / deficit cycles
- recall_24h     = deficit cycles alerted >= 24 hours before the deficit / deficit cycles (target >= 70%)
- lead time      = hours between the alert and the deficit (deficit cycles alerted in time)
"""
import numpy as np
import pandas as pd


def cycle_alerts(snaps: pd.DataFrame, alert: pd.Series) -> pd.DataFrame:
    """First alert per cycle, only among snapshots before the event."""
    usable = snaps[alert.to_numpy() & ~snaps.already_event.to_numpy()]
    first = usable.groupby(["customer_id", "cycle_index"]).t.min().rename("first_alert_at")
    cycles = snaps.groupby(["customer_id", "cycle_index"]).event_at.first()
    out = pd.concat([cycles, first], axis=1).reset_index()
    out["lead_hours"] = (out.event_at - out.first_alert_at).dt.total_seconds() / 3600
    return out


def score(snaps: pd.DataFrame, alert: pd.Series) -> dict:
    return summarize_cycles(cycle_alerts(snaps, alert))


def summarize_cycles(c: pd.DataFrame) -> dict:
    had = c.event_at.notna()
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


def pr_curve(snaps: pd.DataFrame, risk: pd.Series, thresholds) -> pd.DataFrame:
    """Cycle-level metrics at every threshold: alert = risk >= threshold."""
    return pd.DataFrame([{"threshold": th, **score(snaps, risk >= th)} for th in thresholds])


def pick_threshold(curve: pd.DataFrame, *, recall_24h: float | None = None,
                   false_alert_rate: float | None = None) -> float | None:
    """Threshold for a matched comparison, chosen on validation data:
    - recall_24h=r: the fewest false alerts among thresholds reaching recall r
    - false_alert_rate=f: the highest recall among thresholds with at most f false alerts
    None when no threshold qualifies."""
    if (recall_24h is None) == (false_alert_rate is None):
        raise ValueError("give exactly one of recall_24h or false_alert_rate")
    if recall_24h is not None:
        ok = curve[curve.recall_24h >= recall_24h]
        best = ok.sort_values(["false_alert_rate", "threshold"], ascending=[True, False])
    else:
        ok = curve[(curve.false_alert_rate <= false_alert_rate) & (curve.alerts > 0)]
        best = ok.sort_values(["recall_24h", "threshold"], ascending=[False, True])
    return None if best.empty else float(best.threshold.iloc[0])


def bootstrap(snaps: pd.DataFrame, alert: pd.Series, n: int = 500, seed: int = 0) -> dict:
    """95% intervals by resampling CUSTOMERS (their cycles are not independent)."""
    c = cycle_alerts(snaps, alert)
    had, alerted = c.event_at.notna(), c.first_alert_at.notna()
    counts = pd.DataFrame({"customer_id": c.customer_id, "alerted": alerted, "had": had,
                           "caught": had & alerted, "caught_24": had & alerted & (c.lead_hours >= 24)})
    per = counts.groupby("customer_id").sum().to_numpy(dtype=float)  # customers x 4
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(per), np.full(len(per), 1 / len(per)), size=n)  # times each customer is drawn
    s = w @ per
    alerted_n, had_n, caught, caught_24 = (np.maximum(s[:, i], 1) if i < 2 else s[:, i] for i in range(4))
    out = {"precision": caught / alerted_n, "false_alert_rate": 1 - caught / alerted_n, "recall_24h": caught_24 / had_n}
    return {k: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) for k, v in out.items()}

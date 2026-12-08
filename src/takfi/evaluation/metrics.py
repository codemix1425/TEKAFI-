"""Cycle-level early-warning metrics.

A customer gets ONE alert per cycle: the first snapshot where the method says "risk",
counted only before the event starts (an alert after it is too late, the cycle counts as missed).
The event is the label's event_at (general allowance exhausted, see labels.py).
Denominators: alerted cycles (precision, false alerts), event cycles (recall), cycles without
an event (false-positive rate).
- precision      = alerted cycles that then had the event (any lead) / alerted cycles
- false_alert    = 1 - precision = alerted cycles without the event / alerted cycles (target <= 20%)
- fpr            = alerted cycles without the event / cycles without the event
- recall_any     = event cycles alerted before the event / event cycles
- recall_24h     = event cycles alerted >= 24 hours before it / event cycles (target >= 70%)
- precision_24h  = event cycles alerted >= 24 hours before it / alerted cycles
- f1_any         = F1(precision, recall_any);  f1_24h = F1(precision_24h, recall_24h)
  (both terms of each F1 use the same condition; the old f1_24h mixed precision at any lead with
  recall at 24 h)
- lead time      = hours between the alert and the event, over event cycles alerted in time
  (median_lead_hours includes leads of 0 h; median_lead_24h only leads >= 24 h)
The event is exhaustion (labels.py), not deficit: event_cycles counts exhaustion cycles.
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
    n_alert, n_had = max(alerted.sum(), 1), max(had.sum(), 1)
    precision, precision_24 = caught.sum() / n_alert, caught_24.sum() / n_alert
    recall_any, recall_24 = caught.sum() / n_had, caught_24.sum() / n_had
    return {
        "cycles": len(c),
        "event_cycles": int(had.sum()),
        "alerts": int(alerted.sum()),
        "precision": precision,
        "false_alert_rate": (alerted & ~had).sum() / n_alert,
        "fpr": (alerted & ~had).sum() / max((~had).sum(), 1),
        "recall_any": recall_any,
        "recall_24h": recall_24,
        "precision_24h": precision_24,
        "f1_any": _f1(precision, recall_any),
        "f1_24h": _f1(precision_24, recall_24),
        "median_lead_hours": float(c.lead_hours[caught].median()) if caught.any() else float("nan"),
        "median_lead_24h": float(c.lead_hours[caught_24].median()) if caught_24.any() else float("nan"),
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

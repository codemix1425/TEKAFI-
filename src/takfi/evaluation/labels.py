"""Labels for snapshots. Used for training targets and scoring, never as features.

Two event definitions per cycle:
- first_exhaustion_at (THE TARGET): start of the first period whose record shows the general
  balance at 0. It comes from observed usage records, so the same label exists in real operator
  data. Missing records can delay it; it is read ex post, after all records arrived.
- first_deficit_at (simulation only): first period where demand was not fully served. Needs the
  hidden demand, so it exists only inside the simulator. Kept for analysis.
In the simulation the two agree almost always (see PLAN.md, phase 4a).

Columns added for the chosen target: event_at, event_ahead (the event starts at or after t in this
cycle), already_event, hours_to_event.
"""
import pandas as pd

TARGETS = ("exhaustion", "deficit")


def exhaustion_events(usage_records: pd.DataFrame, social_counts: bool = False) -> pd.DataFrame:
    """First period per (customer, cycle) whose observed general balance is 0.
    social_counts: also count a limited social balance at 0. Needed only when social data does NOT
    fall back to general (sensitivity run); with fallback an empty social quota is not a shortage."""
    zero_mask = usage_records.general_balance_mb.eq(0).fillna(False)
    if social_counts:
        zero_mask |= usage_records.social_balance_mb.eq(0).fillna(False)
    zero = usage_records[zero_mask]
    first = zero.groupby(["customer_id", "cycle_index"]).period_start.min().rename("first_exhaustion_at")
    return first.reset_index()


def attach_labels(snaps: pd.DataFrame, truth_cycles: pd.DataFrame, usage_records: pd.DataFrame | None = None,
                  target: str = "exhaustion", social_counts: bool = False) -> pd.DataFrame:
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if target == "exhaustion" and usage_records is None:
        raise ValueError("the exhaustion target needs the observed usage_records")
    out = snaps.merge(truth_cycles[["customer_id", "cycle_index", "first_deficit_at"]],
                      on=["customer_id", "cycle_index"], how="left", validate="many_to_one")
    if usage_records is not None:
        out = out.merge(exhaustion_events(usage_records, social_counts), on=["customer_id", "cycle_index"], how="left",
                        validate="many_to_one")
    out["event_at"] = out["first_exhaustion_at" if target == "exhaustion" else "first_deficit_at"]
    hours = (out.event_at - out.t).dt.total_seconds() / 3600
    out["already_event"] = hours < 0
    out["event_ahead"] = hours >= 0
    out["hours_to_event"] = hours.where(out.event_ahead)
    return out

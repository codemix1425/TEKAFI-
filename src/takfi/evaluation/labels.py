"""Labels for snapshots. Used for training targets and scoring, never as features.

Two event definitions per cycle:
- first_exhaustion_at (THE TARGET): start of the first period whose record shows the general
  balance at 0. It comes from observed usage records, so the same label exists in real operator
  data. Missing records can delay it; it is read ex post, after all records arrived.
- first_deficit_at (simulation only): first period where demand was not fully served. Needs the
  hidden demand, so it exists only inside the simulator. Kept for analysis.
In the simulation the two agree almost always (see PLAN.md, phase 4a).

Columns added for the chosen target: event_at, event_ahead (the event starts at or after t in this
cycle), already_event, hours_to_event. For exhaustion also event_known_at (when the record that
shows the zero arrived) and, at each snapshot, what the system can know at t:
- known_event_at_t: the event's record had arrived by t (the system can see it already happened)
- eligible_at_t   = not known_event_at_t (a decision is still asked for at t)
- target_at_t     = an exhaustion the system does not know about yet: event ahead, or already
                    happened but its record has not arrived. (already_event / event_ahead use the
                    ex-post label and are kept for the existing reports.)
Three different things, never mixed: exhaustion (a balance reached 0, observable), deficit
(demand not served, simulation only) and an empty quota the plan never had (not an event).
"""
import pandas as pd

TARGETS = ("exhaustion", "deficit")


def exhaustion_events(usage_records: pd.DataFrame, social_counts: bool = False,
                      grants: pd.DataFrame | None = None) -> pd.DataFrame:
    """First period per (customer, cycle) whose observed general balance is 0, and when that record
    arrived. social_counts: also count a social balance at 0, only in cycles that HAVE a limited
    social quota (from the grants). Needed only when social data does NOT fall back to general
    (sensitivity run); with fallback an empty social quota is not a shortage."""
    zero_mask = usage_records.general_balance_mb.eq(0).fillna(False)
    if social_counts:
        if grants is None:
            raise ValueError("social_counts needs the grants, to skip plans without a social quota")
        sg = grants[(grants.kind == "social") & grants.initial_mb.notna() & (grants.initial_mb > 0)]
        has = pd.MultiIndex.from_frame(sg[["customer_id", "cycle_index"]].drop_duplicates())
        in_cycle = pd.MultiIndex.from_frame(usage_records[["customer_id", "cycle_index"]]).isin(has)
        zero_mask |= usage_records.social_balance_mb.eq(0).fillna(False) & in_cycle
    zero = usage_records[zero_mask].sort_values("period_start")
    if "record_available_at" not in zero:  # arrival unknown: the event is never "known" early
        zero = zero.assign(record_available_at=pd.NaT)
    first = zero.groupby(["customer_id", "cycle_index"]).agg(first_exhaustion_at=("period_start", "first"),
                                                              event_known_at=("record_available_at", "first"))
    return first.reset_index()


def attach_labels(snaps: pd.DataFrame, truth_cycles: pd.DataFrame, usage_records: pd.DataFrame | None = None,
                  target: str = "exhaustion", social_counts: bool = False,
                  grants: pd.DataFrame | None = None) -> pd.DataFrame:
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if target == "exhaustion" and usage_records is None:
        raise ValueError("the exhaustion target needs the observed usage_records")
    out = snaps.merge(truth_cycles[["customer_id", "cycle_index", "first_deficit_at"]],
                      on=["customer_id", "cycle_index"], how="left", validate="many_to_one")
    if usage_records is not None:
        out = out.merge(exhaustion_events(usage_records, social_counts, grants), on=["customer_id", "cycle_index"],
                        how="left", validate="many_to_one")
    out["event_at"] = out["first_exhaustion_at" if target == "exhaustion" else "first_deficit_at"]
    hours = (out.event_at - out.t).dt.total_seconds() / 3600
    out["already_event"] = hours < 0
    out["event_ahead"] = hours >= 0
    out["hours_to_event"] = hours.where(out.event_ahead)
    if target == "exhaustion":
        known = out.event_known_at.notna() & (out.event_known_at <= out.t)
        out["known_event_at_t"] = known
        out["eligible_at_t"] = ~known
        out["target_at_t"] = out.event_at.notna() & ~known
    return out

"""Labels for snapshots, from truth. Used for training targets and scoring, never as features."""
import pandas as pd


def attach_labels(snaps: pd.DataFrame, truth_cycles: pd.DataFrame) -> pd.DataFrame:
    """Adds: deficit_ahead (a deficit starts at or after t in this cycle), already_deficit,
    hours_to_deficit. first_deficit_at is the start of the first period the plan could not cover."""
    cyc = truth_cycles[["customer_id", "cycle_index", "first_deficit_at"]]
    out = snaps.merge(cyc, on=["customer_id", "cycle_index"], how="left", validate="many_to_one")
    hours = (out.first_deficit_at - out.t).dt.total_seconds() / 3600
    out["already_deficit"] = hours < 0
    out["deficit_ahead"] = hours >= 0
    out["hours_to_deficit"] = hours.where(out.deficit_ahead)
    return out

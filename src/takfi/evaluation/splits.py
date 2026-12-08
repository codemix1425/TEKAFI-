"""Train / validation / calibration / test split, by customer AND by time.

- Every customer belongs to exactly one group. The group comes from a stable hash of the
  customer id (not the row order, not the seed), ranked inside each plan so every group gets
  a similar plan mix.
- Time is cut by a calendar DATE, not by cycle number: customers start on different days, so
  "cycles 1-2" of one customer can overlap "cycle 3" of another (48.7% did on n10000). The cutoff is
  the first start of a test cycle. train, validation and calibration keep only cycles that RENEW
  on or before the cutoff; test keeps only the last cycle of test customers (all start on or
  after it). The model never sees these customers, nor any day of the test period.
- validation: choose settings and alert threshold. calibration: isotonic / quantile correction
  only. test: opened once, at the end.
"""
import hashlib

import numpy as np
import pandas as pd

SHARES = {"train": 0.60, "validation": 0.15, "calibration": 0.10, "test": 0.15}
FIT_CYCLES = (1, 2)
TEST_CYCLE = 3


def _hash01(customer_id: str) -> float:
    return int(hashlib.sha256(customer_id.encode()).hexdigest()[:12], 16) / 16**12


def assign_groups(subscriptions: pd.DataFrame) -> pd.Series:
    """customer_id -> group, stratified by plan."""
    s = subscriptions.drop_duplicates("customer_id")[["customer_id", "plan_id"]].copy()
    s["h"] = s.customer_id.map(_hash01)
    s = s.sort_values(["plan_id", "h"])
    # position inside the plan, offset by the plan's own hash so small plans do not all start in train
    pos = s.groupby("plan_id").cumcount() / s.groupby("plan_id").customer_id.transform("size")
    offset = s.plan_id.map(_hash01)
    q = (pos + offset) % 1.0
    edges = np.cumsum(list(SHARES.values()))
    s["group"] = np.array(list(SHARES))[np.searchsorted(edges, q.to_numpy(), side="right").clip(max=len(SHARES) - 1)]
    return s.set_index("customer_id").group


def cutoff(billing_cycles: pd.DataFrame, groups: pd.Series) -> pd.Timestamp:
    """First start of a test cycle: nothing used for fitting may reach past it."""
    c = billing_cycles[billing_cycles.customer_id.map(groups).eq("test") & (billing_cycles.cycle_index == TEST_CYCLE)]
    return c.cycle_start.min()


def split(snaps: pd.DataFrame, groups: pd.Series, billing_cycles: pd.DataFrame,
          cut: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """snaps must carry customer_id, cycle_index and t. cut: the saved cutoff (needed when the
    test customers are not loaded: it is computed from their cycles)."""
    cut = cutoff(billing_cycles, groups) if cut is None else cut
    renew = billing_cycles.set_index(["customer_id", "cycle_index"]).renewal_date
    snap_renew = pd.Series(renew.reindex(pd.MultiIndex.from_frame(snaps[["customer_id", "cycle_index"]])).to_numpy(),
                           index=snaps.index)
    g = snaps.customer_id.map(groups)
    fit = snaps.cycle_index.isin(FIT_CYCLES) & (snap_renew <= cut)
    return {name: snaps[(g == name) & ((snaps.cycle_index == TEST_CYCLE) if name == "test" else fit)]
            for name in SHARES}

"""Boundary cases (criterion 41): edges of the cycle, of the balance and of the data."""
from datetime import timedelta

import pandas as pd

from takfi.engine import GENERAL, SOCIAL
from takfi.evaluation.labels import exhaustion_events
from takfi.evaluation.metrics import score
from test_engine_hand_cases import GB, H6, T0, addon, plan, wallet


def test_addon_bought_hours_before_renewal_survives_and_is_used_after_the_new_plan():
    p = plan(1, 0, cycle_days=30)
    w = wallet(p)
    renewal = T0 + timedelta(days=30)
    w.add_addon(addon(2, 0, validity_days=7), renewal - H6)
    w.start_cycle(p, renewal)
    assert w.balance_mb(GENERAL, renewal) == 3 * GB
    r = w.consume(renewal, GB + 100, 0)
    assert r.debits[0].mb == GB and r.general_balance_mb == 2 * GB - 100  # new plan first, add-on after


def test_demand_exactly_equal_to_balance_empties_it_without_a_deficit():
    """The observable label says 'exhausted', the simulated one says 'no deficit'. This is the known
    rare disagreement between the two (3 of 3,000 cycles on n1000)."""
    w = wallet(plan(1, 0))
    r = w.consume(T0, GB, 0)
    assert (r.general_balance_mb, r.deficit_mb) == (0, 0) and w.first_deficit_at is None


def test_zero_social_quota_sends_all_social_demand_to_general():
    w = wallet(plan(2, 0))
    r = w.consume(T0, 0, 500)
    assert (r.general_balance_mb, r.deficit_mb) == (2 * GB - 500, 0)


def test_deficit_in_the_last_period_before_renewal():
    p = plan(1, 0, cycle_days=1)
    w = wallet(p)
    for k in range(3):
        assert w.consume(T0 + k * H6, 300, 0).deficit_mb == 0
    last = w.consume(T0 + 3 * H6, 300, 0)
    assert last.deficit_mb == 4 * 300 - GB and w.first_deficit_at == T0 + 3 * H6
    w.start_cycle(p, T0 + timedelta(days=1))
    assert w.first_deficit_at is None and w.balance_mb(GENERAL, T0 + timedelta(days=1)) == GB


def _records(balances, cycle=1):
    starts = pd.date_range("2027-01-01", periods=len(balances), freq="6h")
    return pd.DataFrame({"customer_id": "A", "cycle_index": cycle, "period_start": starts,
                         "general_balance_mb": pd.array(balances, dtype="Int64"),
                         "social_balance_mb": pd.array([None] * len(balances), dtype="Int64")})


def test_exhaustion_label_when_the_zero_record_is_missing_moves_to_the_next_record():
    ev = exhaustion_events(_records([500, 100, None, 0, 0]))
    assert ev.first_exhaustion_at.iloc[0] == pd.Timestamp("2027-01-01 18:00")  # a 6 h late label, never early


def test_balance_refilled_by_an_addon_after_zero_keeps_the_first_exhaustion():
    ev = exhaustion_events(_records([100, 0, 2048, 0]))
    assert ev.first_exhaustion_at.iloc[0] == pd.Timestamp("2027-01-01 06:00")


def test_alert_6_hours_before_the_event_counts_as_caught_but_not_24h_ahead():
    t = pd.date_range("2027-01-01", periods=4, freq="6h")
    s = pd.DataFrame({"customer_id": "A", "cycle_index": 1, "t": t, "event_at": t[3], "already_event": False})
    r = score(s, pd.Series([False, False, True, False]))
    assert (r["recall_any"], r["recall_24h"], r["median_lead_hours"]) == (1.0, 0.0, 6.0)


def test_alert_at_the_event_snapshot_itself_has_zero_lead_and_counts():
    t = pd.date_range("2027-01-01", periods=2, freq="6h")
    s = pd.DataFrame({"customer_id": "A", "cycle_index": 1, "t": t, "event_at": t[1], "already_event": False})
    r = score(s, pd.Series([False, True]))
    assert r["recall_any"] == 1.0 and r["median_lead_hours"] == 0

"""The six hand-computed cases of docs/hand_cases.md."""
from datetime import datetime, timedelta

from takfi.catalog import Addon, Plan
from takfi.engine import GENERAL, SOCIAL, Wallet

T0 = datetime(2026, 1, 1)
H6 = timedelta(hours=6)
GB = 1024


def plan(general_gb, social_gb, fallback=True, cycle_days=30):
    return Plan(plan_id="p", name="p", general_gb=general_gb, social_gb=social_gb, price_halala=100,
                source_id="test", cycle_days=cycle_days, social_fallback_to_general=fallback)


def addon(general_gb, social_gb, validity_days):
    return Addon(addon_id="a", name="a", general_gb=general_gb, social_gb=social_gb, price_halala=100,
                 source_id="test", validity_days=validity_days, includes_minutes=False)


def wallet(p):
    w = Wallet()
    w.start_cycle(p, T0)
    return w


def test_case1_mixed_demand_with_fallback():
    r = wallet(plan(6, 1)).consume(T0, GB // 2, 2 * GB)
    assert (r.general_balance_mb, r.social_balance_mb, r.deficit_mb) == (4608, 0, 0)
    assert sum(d.mb for d in r.debits) == r.general_served_mb + r.social_served_mb


def test_case2_social_overflows_into_general():
    r = wallet(plan(5, 1)).consume(T0, 0, 2 * GB)
    assert (r.general_balance_mb, r.social_balance_mb, r.deficit_mb) == (4 * GB, 0, 0)


def test_case3_no_fallback_gives_social_deficit():
    r = wallet(plan(5, 1, fallback=False)).consume(T0, 0, 2 * GB)
    assert (r.general_balance_mb, r.social_balance_mb) == (5 * GB, 0)
    assert (r.social_served_mb, r.social_deficit_mb) == (GB, GB)


def test_case4_general_never_takes_social():
    w = wallet(plan(1, 5))
    r = w.consume(T0, 2 * GB, 0)
    assert (r.general_served_mb, r.general_deficit_mb, r.social_balance_mb) == (GB, GB, 5 * GB)
    assert w.depleted_at == {GENERAL: T0}
    assert w.first_deficit_at == T0


def test_case5_plan_before_addon_then_addon_expires():
    w = wallet(plan(1, 0))
    w.add_addon(addon(2, 0, validity_days=1), T0)
    r = w.consume(T0, GB + 512, 0)
    assert r.debits[0].mb == GB  # plan emptied first
    assert (r.general_balance_mb, r.deficit_mb) == (2 * GB - 512, 0)
    r = w.consume(T0 + timedelta(days=1), 100, 0)  # add-on expired exactly now
    assert (r.general_served_mb, r.general_deficit_mb, r.general_balance_mb) == (0, 100, 0)


def test_case6_depletion_timing_and_renewal_without_carry_over():
    p = plan(2, 1, cycle_days=30)
    w = wallet(p)
    r1 = w.consume(T0, GB, 600)           # general 1024, social 424 left
    r2 = w.consume(T0 + H6, 0, 600)       # social empty, 176 MB from general
    r3 = w.consume(T0 + 2 * H6, GB, 0)    # 848 served, 176 short
    assert (r1.general_balance_mb, r1.social_balance_mb) == (1024, 424)
    assert (r2.general_balance_mb, r2.social_balance_mb, r2.deficit_mb) == (848, 0, 0)
    assert (r3.general_balance_mb, r3.deficit_mb) == (0, 176)
    assert w.depleted_at == {SOCIAL: T0 + H6, GENERAL: T0 + 2 * H6}
    assert w.first_deficit_at == T0 + 2 * H6

    renewal = T0 + timedelta(days=30)
    w.start_cycle(p, renewal)
    assert (w.balance_mb(GENERAL, renewal), w.balance_mb(SOCIAL, renewal)) == (2 * GB, GB)
    assert w.depleted_at == {} and w.first_deficit_at is None


def test_carryover_keeps_unused_general_for_one_cycle_only():
    p = plan(2, 1).model_copy(update={"carryover_general": True})
    w = wallet(p)
    w.consume(T0, GB // 2, 0)
    second = T0 + timedelta(days=30)
    w.start_cycle(p, second)
    assert (w.balance_mb(GENERAL, second), w.balance_mb(SOCIAL, second)) == (2 * GB + 1536, GB)
    w.consume(second, GB, 0)  # carried data is used first: 512 of it left, will lapse
    third = T0 + timedelta(days=60)
    w.start_cycle(p, third)
    assert w.balance_mb(GENERAL, third) == 4 * GB  # only the untouched 2 GB plan grant moves on

"""Phase 2 generator: integrity, engine consistency, observation rules, reproducibility, key cases."""
import numpy as np
import pandas as pd
import pytest

from takfi import catalog
from takfi.generator.changes import INCREASES
from takfi.generator.config import load_config
from takfi.generator.run import FORBIDDEN_IN_OBSERVED, OBSERVED, generate
from takfi.validation import checks
from takfi.validation.report import increase_outcomes


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def tables(cfg):
    return generate(cfg)


def test_size_100_customers_3_full_cycles(tables):
    assert len(tables["customers"]) == 100
    cyc = tables["billing_cycles"]
    assert (cyc.groupby("customer_id").size() == 3).all()
    periods = tables["truth_periods"].groupby("customer_id").size()
    days = tables["subscriptions"].merge(tables["customers"], on="customer_id").apply(
        lambda r: catalog.load(r.operator).plans[r.plan_id].cycle_days, axis=1)
    assert (periods.values == (days * 3 * 4).values).all()
    assert set(tables["customers"].operator) == {"stc", "mobily", "zain"}
    assert tables["subscriptions"].start_date.nunique() >= 10  # renewal dates differ


@pytest.mark.parametrize("check", checks.ALL, ids=lambda c: c.__name__)
def test_integrity_check(tables, check):
    assert check(tables) == []


def test_reproducible_with_seed_42(cfg, tables):
    again = generate(cfg)
    for name, df in tables.items():
        pd.testing.assert_frame_equal(df, again[name], obj=name)


def test_another_seed_gives_other_data(cfg, tables):
    other = generate({**cfg, "seed": 7})
    assert not tables["truth_periods"].general_demand_mb.equals(other["truth_periods"].general_demand_mb)


def test_every_scenario_is_present(cfg, tables):
    counts = tables["truth_profiles"].scenario.value_counts()
    minimum = cfg["scenarios"]["min_customers_per_scenario"]
    assert set(counts.index) == set(cfg["scenarios"]["scenarios"])
    assert (counts >= minimum).all()


def test_scenarios_overlap(tables):
    ch = tables["truth_changes"]
    assert (ch.role == "secondary").any()
    multi = ch[ch.customer_id.isin(tables["truth_profiles"].query("scenario == 'multiple_changes'").customer_id)]
    assert (multi[multi.role == "primary"].groupby("customer_id").size() >= 2).all()


def test_outcome_balance(tables):
    rate = tables["truth_cycles"].had_deficit.mean()
    assert 0.2 <= rate <= 0.45, rate


def test_increase_with_and_without_deficit_and_heavy_by_nature(tables):
    inc = increase_outcomes(tables)
    assert inc.had_deficit.any() and (~inc.had_deficit).any()
    heavy = tables["truth_cycles"].query("scenario == 'high_stable'")
    assert len(heavy) and heavy.customer_id.isin(tables["truth_changes"].customer_id).sum() == 0


def test_zero_usage_is_not_missing(tables):
    u = tables["usage_records"]
    zero = u[(u.general_used_mb == 0) & (u.social_used_mb == 0)]
    assert len(zero) and zero.record_available_at.notna().all()
    missing = u[u.is_missing]
    assert len(missing) and missing.general_used_mb.isna().all() and missing.record_available_at.isna().all()


def test_late_records_are_not_visible_before_arrival(tables):
    u = tables["usage_records"]
    late = u[(u.record_available_at - u.period_end) > pd.Timedelta(hours=6)]
    assert len(late)
    row = late.iloc[0]
    as_of = row.period_end + pd.Timedelta(hours=1)  # the period is over, the record is not here yet
    visible = u[(u.customer_id == row.customer_id) & (u.record_available_at <= as_of)]
    assert row.period_start not in set(visible.period_start)


def test_addons_bought_and_some_expire_before_renewal(tables):
    buys = tables["addon_purchases"].merge(tables["billing_cycles"], on=["customer_id", "cycle_index"])
    ops = tables["customers"].set_index("customer_id").operator
    assert len(buys) and (buys.expires_at < buys.renewal_date).any()
    assert all(catalog.load(ops[r.customer_id]).addons.get(r.addon_id) for r in buys.itertuples())


def test_social_fallback_actually_used(tables):
    d = tables["allowance_debits"]
    assert ((d.usage_kind == "social") & (d.grant_kind == "general")).any()


def test_model_facing_tables_have_no_truth_columns(tables):
    for name in OBSERVED:
        assert not set(tables[name].columns) & FORBIDDEN_IN_OBSERVED, name


def test_deficit_example_from_the_brief():
    """4 GB left, 6 GB wanted, plan stops at zero: demand 6, served 4, deficit 2."""
    from datetime import datetime

    from takfi.engine import Wallet
    plan = catalog.load("zain").plans["zain_shabab_49"].model_copy(update={"general_gb": 4, "social_gb": 0})
    w = Wallet()
    w.start_cycle(plan, datetime(2027, 1, 1))
    r = w.consume(datetime(2027, 1, 1), 6 * 1024, 0)
    assert (r.general_demand_mb, r.general_served_mb, r.general_deficit_mb) == (6144, 4096, 2048)


def test_increase_changes_are_hidden_but_recorded(tables):
    ch = tables["truth_changes"]
    inc = ch[ch.scenario.isin(INCREASES)]
    assert inc.start_at.notna().all()
    assert {"is_permanent", "planned_end_at", "planned_duration_days"} <= set(ch.columns)
    assert np.all(inc.is_permanent == inc.planned_end_at.isna())


def test_sensitivity_runs_keep_integrity_under_the_flipped_rules():
    """The assumed rules can be flipped for a sensitivity run, and the replay check follows them."""
    from takfi.validation.checks import run_all
    for overrides in ({"social_fallback_to_general": False}, {"plan_before_addons": False}):
        t = generate(load_config(n_customers=30, rule_overrides=overrides))
        assert all(not v for v in run_all(t, rule_overrides=overrides).values())
    # replaying with the default order must notice add-ons drawn before the plan.
    # (A missing fallback is not flagged: the replay checks that debits are allowed, not that every allowed one happened.)
    t = generate(load_config(n_customers=60, rule_overrides={"plan_before_addons": False}))
    assert run_all(t)["debits_follow_plan_rules"]

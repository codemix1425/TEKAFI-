from datetime import datetime, timedelta

import pytest

from takfi import catalog
from takfi.catalog import Addon, Catalog, OperatorRules, Plan
from takfi.decision.optimizer import daily_budget, recommend
from takfi.engine import Wallet

T0 = datetime(2026, 1, 1)
GB = 1024
RULES = OperatorRules(social_fallback_to_general=True, plan_before_addons=True, social_apps=[], payg_halala_per_mb=None)


def plan(general_gb, social_gb):
    return Plan(operator="zain", plan_id="p", name="p", general_gb=general_gb, social_gb=social_gb,
                price_halala=100, source_id="t", cycle_days=10, social_fallback_to_general=True)


def addon(aid, general_gb, social_gb, price, days):
    return Addon(operator="zain", addon_id=aid, name=aid, general_gb=general_gb, social_gb=social_gb,
                 price_halala=price, source_id="t", validity_days=days, includes_minutes=False)


def setup(p, addons, daily_g, daily_s):
    w = Wallet()
    renewal = w.start_cycle(p, T0)
    cat = Catalog(operator="zain", rules=RULES, plans={"p": p}, addons={a.addon_id: a for a in addons})
    forecast = [(T0 + timedelta(hours=6 * i), daily_g // 4, daily_s // 4) for i in range(40)]
    return w, cat, renewal, forecast


def test_no_purchase_when_forecast_fits_and_budget_is_balance_per_day():
    w, cat, renewal, fc = setup(plan(10, 5), [], daily_g=GB // 2, daily_s=GB // 4)
    rec = recommend(w, cat, T0, renewal, fc)
    assert rec.best is None and rec.best_partial is None and rec.no_purchase.deficit_mb == 0
    assert (rec.budget.general_mb_per_day, rec.budget.social_mb_per_day) == (1024, 512)


def test_cheapest_cover_respects_validity_and_data_type():
    # needs 20 GB general over 10 days, plan has 10: deficit 10 GB general
    cheap_short = addon("short", 20, 0, 1000, 3)    # expires after 3 days: does not cover
    social_only = addon("social", 0, 20, 1500, 30)  # wrong data type
    good = addon("good", 10, 0, 3000, 30)
    big = addon("big", 50, 0, 5000, 30)
    w, cat, renewal, fc = setup(plan(10, 50), [cheap_short, social_only, good, big], daily_g=2 * GB, daily_s=0)
    rec = recommend(w, cat, T0, renewal, fc)
    assert rec.no_purchase.general_deficit_mb == 10 * GB
    assert rec.best.addon_ids == ("good",) and rec.best.unused_addon_mb == 0
    assert all(o.cost_halala >= rec.best.cost_halala for o in rec.alternatives)


def test_social_deficit_can_be_covered_by_general_addon_through_fallback():
    general = addon("general", 5, 0, 2000, 30)
    w, cat, renewal, fc = setup(plan(10, 1), [general], daily_g=0, daily_s=GB // 2)  # needs 5 GB social
    rec = recommend(w, cat, T0, renewal, fc)
    assert rec.no_purchase.deficit_mb == 0  # 4 GB social overflow fits in 10 GB general


def test_partial_when_nothing_covers():
    tiny = addon("tiny", 1, 0, 500, 30)
    w, cat, renewal, fc = setup(plan(1, 0), [tiny], daily_g=2 * GB, daily_s=0)
    rec = recommend(w, cat, T0, renewal, fc)
    assert rec.best is None and rec.best_partial.addon_ids == ("tiny", "tiny")


def test_only_same_operator_catalog_is_accepted():
    w = Wallet()
    renewal = w.start_cycle(catalog.load("zain").plans["zain_shabab_49"], T0)
    with pytest.raises(ValueError):
        recommend(w, catalog.load("mobily"), T0, renewal, [])
    assert daily_budget(w, T0, renewal).days_left == 28

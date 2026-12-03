from datetime import datetime

import pytest

from takfi import catalog
from takfi.engine import Wallet


def test_each_operator_loads_only_its_own_offers():
    for op, cat in catalog.load_all().items():
        assert cat.plans
        assert {o.operator for o in [*cat.plans.values(), *cat.addons.values()]} == {op}


def test_no_unlimited_general_data_plans():
    for cat in catalog.load_all().values():
        assert all(p.general_gb is not None for p in cat.plans.values())


def test_integer_units_and_stc_addon_column_order():
    stc = catalog.load("stc")
    plan = stc.plans["sawa_flex_65"]
    assert (plan.general_mb, plan.social_mb, plan.price_halala) == (10240, 15360, 7475)
    like = stc.addons["addon_like"]  # the stc table lists social BEFORE data
    assert (like.general_gb, like.social_gb) == (10, 15)


def test_promo_bonus_is_part_of_the_total():
    for cat in catalog.load_all().values():
        for p in cat.plans.values():
            assert p.promo_bonus_general_gb <= p.general_gb
            assert p.social_gb is None or p.promo_bonus_social_gb <= p.social_gb


def test_engine_rejects_another_operators_addon():
    w = Wallet()
    w.start_cycle(catalog.load("zain").plans["zain_shabab_49"], datetime(2026, 1, 1))
    with pytest.raises(ValueError):
        w.add_addon(catalog.load("stc").addons["addon_weekly"], datetime(2026, 1, 2))


def test_zain_addons_are_zain_and_general_only():
    zain = catalog.load("zain")
    assert len(zain.addons) == 10
    assert all(a.operator == "zain" and a.social_gb == 0 for a in zain.addons.values())
    assert zain.addons["zain_add_5gb_1m"].price_halala == 8625


def test_every_operator_has_addons_for_recommendations():
    for op, cat in catalog.load_all().items():
        assert cat.addons, op
    assert catalog.load("mobily").addons["mob_add_75_90_60"].social_gb == 90

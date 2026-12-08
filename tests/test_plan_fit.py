"""Plan fit: shortfall arithmetic, cheapest add-on mix, social overflow, need sampling."""
import numpy as np

from takfi import catalog
from takfi.catalog import MB_PER_GB
from takfi.decision.plan_fit import _cheapest, plan_costs, sample_need

GB = MB_PER_GB


def test_cheapest_mix_is_minimal():
    cat = catalog.load("zain")
    addons = [a for a in cat.addons.values() if a.validity_days >= 7]
    cost = _cheapest(addons, "general", 12)
    assert cost[0] == 0
    # brute force over up to 4 add-ons
    from itertools import combinations_with_replacement
    for x in (1, 3, 6, 12):
        best = min(sum(a.price_halala for a in c) for k in range(1, 5) for c in combinations_with_replacement(addons, k)
                   if sum(a.general_gb for a in c) >= x)
        assert cost[x] == best


def test_no_addon_when_need_fits_and_cost_is_plan_price():
    cat = catalog.load("zain")
    plan = cat.plans["zain_shabab_79"]  # 15 GB general, 15 GB social, 28 days
    need = np.array([[10 * GB, 10 * GB]] * 5, float)
    c = plan_costs(plan, need, cat)
    assert not c["needs_addon"].any()
    assert np.allclose(c["monthly_sar"], plan.price_halala * 30 / plan.cycle_days / 100)


def test_social_overflow_uses_general_with_fallback():
    cat = catalog.load("zain")
    plan = cat.plans["zain_shabab_79"]  # fallback: social overflow comes out of general
    assert plan.social_fallback_to_general
    fits = plan_costs(plan, np.array([[10 * GB, 19 * GB]], float), cat)    # 10 + 4 overflow <= 15
    short = plan_costs(plan, np.array([[10 * GB, 25 * GB]], float), cat)   # 10 + 10 overflow > 15
    assert not fits["needs_addon"][0] and short["needs_addon"][0]
    assert short["monthly_sar"][0] > fits["monthly_sar"][0]


def test_sample_need_scales_with_days_and_keeps_pairs():
    days = np.array([[100.0, 10.0]] * 20)
    need = sample_need(days, 30, np.random.default_rng(0), n=50)
    assert need.shape == (50, 2)
    assert np.allclose(need[:, 0], 3000) and np.allclose(need[:, 1], 300)

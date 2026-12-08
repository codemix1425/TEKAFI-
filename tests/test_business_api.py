"""Business impact arithmetic and the static API wiring (no data run needed)."""
import pytest

from takfi.business.impact import impact


def test_impact_net_is_support_plus_margin_minus_goodwill():
    e = {"shortage_cycles_avoided": 0.1, "extra_spend_sar": 10.0, "unneeded_purchases": 0.05}
    a = {"follow_rate": 0.5, "p_contact_when_short": 0.2, "contact_cost_sar": 10, "addon_margin": 0.5,
         "goodwill_cost_per_unneeded_sar": 4}
    r = impact(e, a, subscribers=1000, cycles=12)
    n = 1000 * 12 * 0.5
    assert r["customer_cycles_following"] == n
    assert r["shortages_avoided"] == round(0.1 * n)
    assert r["support_savings_sar"] == round(0.1 * n * 0.2 * 10)
    assert r["extra_addon_margin_sar"] == round(10 * n * 0.5)
    assert r["goodwill_cost_sar"] == round(0.05 * n * 4)
    assert r["net_sar"] == round(0.1 * n * 0.2 * 10 + 10 * n * 0.5 - 0.05 * n * 4)


def test_impact_zero_follow_rate_is_zero():
    e = {"shortage_cycles_avoided": 0.3, "extra_spend_sar": 5.0, "unneeded_purchases": 0.1}
    a = {"follow_rate": 0.0, "p_contact_when_short": 0.1, "contact_cost_sar": 12, "addon_margin": 0.7,
         "goodwill_cost_per_unneeded_sar": 3}
    assert impact(e, a, 10**6, 12)["net_sar"] == 0


def test_api_module_imports_and_lists_routes():
    pytest.importorskip("fastapi")
    from takfi.api.main import app
    paths = {r.path for r in app.routes}
    for p in ("/customers/{cid}/status", "/customers/{cid}/forecast", "/customers/{cid}/explain",
              "/customers/{cid}/recommendations", "/customers/{cid}/whatif", "/customers/{cid}/dna",
              "/operator/overview", "/operator/risk-list", "/business/impact"):
        assert p in paths, p

"""Postpaid arithmetic: bill and overage, social counted in general, payments, risk segments, offers."""
import numpy as np
import pandas as pd

from takfi import catalog
from takfi.catalog import MB_PER_GB
from takfi.postpaid import core

GB = MB_PER_GB
CFG = {"installment_months": [3, 6, 9], "essentials_days": 7}


def _plan(op, pid):
    return next(p for p in core.load()[1][op] if p.plan_id == pid)


def test_catalog_prices_are_the_official_ones():
    raw, plans = core.load()
    assert {p.plan_id: p.price_halala for p in plans["stc"]}["stc_2_lite"] == 14500
    assert {p.plan_id: p.price_halala for p in plans["mobily"]}["mobily_65"] == 7475
    assert sum(len(v) for v in plans.values()) == 19


def test_bill_is_fee_when_within_quota_and_fee_plus_cheapest_addons_when_over():
    cat = catalog.load("zain")
    p = _plan("zain", "zain_120")  # 30 GB general, 45 GB social, 120 SAR
    c = core.charges(p, np.array([[20 * GB, 40 * GB], [33 * GB, 10 * GB]], float), cat)
    assert c["bill"][0] == 120 and not c["over"][0]
    assert c["over"][1] and abs(c["short_gb"][1] - 3) < 1e-9
    from takfi.decision.plan_fit import _cheapest
    addons = [a for a in cat.addons.values() if a.validity_days >= 7]
    assert c["extra"][1] == _cheapest(addons, "general", 3)[3] / 100


def test_social_not_stated_counts_in_general_and_unlimited_never_over():
    cat = catalog.load("mobily")
    small = _plan("mobily", "mobily_65")   # 8 GB, social not stated
    assert core.charges(small, np.array([[5 * GB, 4 * GB]]), cat)["over"][0]  # 5 + 4 > 8
    unl = _plan("mobily", "mobily_400")
    assert core.charges(unl, np.array([[900 * GB, 900 * GB]]), cat)["bill"][0] == 460


def test_payment_behaviours_and_segments():
    today = pd.Timestamp("2027-04-15")
    dates = [today - pd.Timedelta(days=30 * k) for k in range(6)][::-1]
    rng = np.random.default_rng(0)
    ok = core.payments([100] * 6, dates, today, "committed", True, 14, rng)
    assert core.outstanding(ok) == 0 and core.risk(ok, 900, True, None, False)["segment"] == "committed"
    bad = core.payments([100] * 6, dates, today, "struggling", False, 14, rng)
    assert core.outstanding(bad) > 0
    r = core.risk(bad, 900, False, None, False)
    assert r["segment"] == "struggling" and r["score"] >= 50
    ev = core.payments([200] * 2, dates[-2:], today, "evader", False, 14, rng)
    assert core.risk(ev, 60, False, None, False)["segment"] == "evader"


def test_offers_installments_and_convert():
    pre = {"name": "x", "price_sar": 80.0, "cycle_days": 28}
    o = core.offers(120.0, 90.0, 90.0, None, pre, CFG, "struggling")
    rec = [x for x in o["installments"] if x["recommended"]]
    assert rec and rec[0]["months"] == 6 and rec[0]["installment_sar"] == 20  # 120/3 = 40 > 22.5; 120/6 = 20
    # struggling: prepaid with a deduction from the arrears on each recharge, the largest of 25/20/15%
    # within the affordable installment (25% of 90 = 22.5): 120 x 25% = 30 no, 20% = 24 no, 15% = 18 yes
    c = o["convert_to_prepaid"]
    assert c["deduction_share"] == 0.15 and c["deduction_sar"] == 18 and c["recharges"] == 7
    assert c["last_deduction_sar"] == 12
    # suggested discount grows with consecutive recharges: 5% (1st), 10% (2nd-3rd), 15% + bonus (4th on)
    assert [(t["discount_pct"], t["price_sar"]) for t in c["discount_tiers"]] == [(5, 76), (10, 72), (15, 68)]
    assert [s["total_sar"] for s in c["schedule"]] == [94, 90, 90, 86, 86, 86, 80]
    assert sum(s["deduction_sar"] for s in c["schedule"]) == 120 and c["after_sar"] == 68
    small = core.offers(60.0, 90.0, 90.0, None, pre, CFG, "struggling")["convert_to_prepaid"]
    assert small["deduction_share"] == 0.25 and small["recharges"] == 4 and small["last_deduction_sar"] == 15
    assert any("مسبق" in s["step"] for s in o["path_instead_of_suspension"])
    # anyone else: no prepaid suggestion
    for seg in ("committed", "forgetful", ""):
        o2 = core.offers(120.0, 90.0, 90.0, None, pre, CFG, seg)
        assert o2["convert_to_prepaid"] is None and not any("مسبق" in s["step"] for s in o2["path_instead_of_suspension"])
    assert core.offers(0, 90, 90, None, pre, CFG) == {"available": False}

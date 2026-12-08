"""Which plan fits this customer: an existing plan of the same operator, or a custom-sized one.

From what is known at t:
1. Usage: the customer's fully observed, uncensored days before t (general, social per day).
   Days on which the balance hit zero are left out (their usage was cut, not chosen), so the
   need of a customer who often runs out is UNDER-estimated: said in the answer.
2. Need over a plan's cycle (C days): block bootstrap of C days (blocks of 3) -> N_SAMPLES samples
   of (general, social), keeping the two together.
3. Every plan of the same operator and category (voice / data): monthly cost = (plan price +
   cheapest add-ons covering the shortfall) * 30 / C, averaged over the samples, plus the share of
   cycles that need no add-on. Social overflow uses general data when the plan allows it.
   Add-ons: those valid >= 7 days (daily packs cannot be stored), any number, cheapest mix
   (unbounded knapsack in whole GB).
4. Custom plan: the general and social GB that cover COVER of the samples, rounded up to sizes an
   operator would sell, priced with the operator's own price curve (least squares on its plans of
   the same category, non-negative). The price is an ESTIMATE for the operator, not an offer.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from takfi.catalog import MB_PER_GB, Catalog, Plan
from takfi.decision import montecarlo as mc

N_SAMPLES = 400
BLOCK = 3
COVER = 0.8
MIN_DAYS = 7
MIN_ADDON_VALIDITY = 7
SIZES = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 120, 150, 200, 250, 300]


def usage_days(rec: pd.DataFrame, t: pd.Timestamp, fallback: bool) -> np.ndarray:
    """(days, 2) MB per day (general, social): full days, every record arrived by t and uncensored."""
    r = rec[(rec.period_start < t)].copy()
    r["ok"] = mc.record_ok(r, fallback) & (r.record_available_at <= t).fillna(False).to_numpy()
    r["day"] = r.period_start.dt.floor("D")
    g = r.groupby("day").agg(n=("ok", "size"), ok=("ok", "all"), g=("general_used_mb", "sum"), s=("social_used_mb", "sum"))
    g = g[(g.n == 4) & g.ok]
    return g[["g", "s"]].to_numpy(float)


def sample_need(days: np.ndarray, n_days: int, rng: np.random.Generator, n: int = N_SAMPLES) -> np.ndarray:
    """(n, 2) total MB over n_days, from blocks of consecutive observed days."""
    L = min(BLOCK, len(days))
    starts = np.arange(len(days) - L + 1)
    k = -(-n_days // L)
    pick = rng.choice(starts, size=(n, k))
    idx = (pick[:, :, None] + np.arange(L)[None, None, :]).reshape(n, -1)[:, :n_days]
    return days[idx].sum(axis=1)


def _cheapest(addons: list, kind: str, max_gb: int) -> np.ndarray:
    """cost[x] = cheapest halalas for >= x GB of `kind` with any number of the add-ons."""
    inf = float("inf")
    cost = np.full(max_gb + 1, inf)
    cost[0] = 0
    items = [(a.general_gb if kind == "general" else a.social_gb, a.price_halala) for a in addons]
    items = [(g, p) for g, p in items if g]
    for x in range(1, max_gb + 1):
        cost[x] = min((cost[max(x - g, 0)] + p for g, p in items), default=inf)
    return cost


def plan_costs(plan: Plan, need: np.ndarray, cat: Catalog) -> dict:
    """Monthly cost of `plan` for every need sample (MB over plan.cycle_days)."""
    g_need, s_need = need[:, 0], need[:, 1]
    s_quota = None if plan.social_gb is None else plan.social_mb
    if s_quota is None:
        s_over = np.zeros(len(need))
    else:
        s_over = np.maximum(s_need - s_quota, 0)
    g_total = g_need + (s_over if plan.social_fallback_to_general else 0)
    s_short = np.zeros(len(need)) if plan.social_fallback_to_general else s_over
    g_short = np.maximum(g_total - (plan.general_mb if plan.general_gb is not None else np.inf), 0)
    addons = [a for a in cat.addons.values() if a.validity_days >= MIN_ADDON_VALIDITY]
    gb = lambda mb: np.ceil(mb / MB_PER_GB).astype(int)
    max_g, max_s = int(gb(g_short).max(initial=0)), int(gb(s_short).max(initial=0))
    cg, cs = _cheapest(addons, "general", max_g), _cheapest(addons, "social", max_s)
    extra = cg[gb(g_short)] + cs[gb(s_short)]
    month = (plan.price_halala + extra) * 30 / plan.cycle_days / 100
    return {"monthly_sar": month, "needs_addon": (g_short > 0) | (s_short > 0)}


def _size(gb: float) -> int:
    return next((s for s in SIZES if s >= gb), int(math.ceil(gb / 50) * 50))


def price_curve(cat: Catalog, category: str) -> tuple[np.ndarray, list]:
    """Non-negative least squares of the 30-day price on (1, general GB, limited social GB,
    unlimited social), over the operator's plans of the category with a 28-30 day cycle."""
    ps = [p for p in cat.plans.values() if p.category == category and 28 <= p.cycle_days <= 31 and p.general_gb is not None]
    X = np.array([[1, p.general_gb, p.social_gb or 0, 1 if p.social_gb is None else 0] for p in ps], float)
    y = np.array([p.price_halala * 30 / p.cycle_days / 100 for p in ps])
    coef, _ = nnls(X, y)
    return coef, ps


def advise(plan: Plan, cat: Catalog, rec: pd.DataFrame, t: pd.Timestamp, spend: list[float], seed: int = 0) -> dict:
    days = usage_days(rec, t, plan.social_fallback_to_general)
    out = {"current": {"id": plan.plan_id, "name": plan.name, "price_sar": plan.price_halala / 100, "cycle_days": plan.cycle_days},
           "observed_days": int(len(days))}
    if len(days) < MIN_DAYS:
        return out | {"available": False, "reason": f"نحتاج {MIN_DAYS} أيام كاملة على الأقل من الاستهلاك"}
    rng = np.random.default_rng(seed)
    month = sample_need(days, 30, rng)
    out["need_per_30_days_gb"] = {k: {"p50": round(float(np.quantile(month[:, i], 0.5)) / MB_PER_GB, 1),
                                      "p80": round(float(np.quantile(month[:, i], COVER)) / MB_PER_GB, 1)}
                                  for i, k in enumerate(("general", "social"))}
    rows = []
    for p in cat.plans.values():
        if p.category != plan.category or p.new_customers_only or p.general_gb is None:
            continue
        need = sample_need(days, p.cycle_days, np.random.default_rng(seed + 1))  # same samples for every plan of a length
        c = plan_costs(p, need, cat)
        rows.append({"id": p.plan_id, "name": p.name, "general_gb": p.general_gb, "social_gb": p.social_gb,
                     "cycle_days": p.cycle_days, "price_sar": p.price_halala / 100,
                     "expected_monthly_sar": round(float(c["monthly_sar"].mean()), 2),
                     "p_no_addon": round(float(1 - c["needs_addon"].mean()), 3),
                     "is_current": p.plan_id == plan.plan_id})
    rows.sort(key=lambda r: (r["expected_monthly_sar"], -r["p_no_addon"]))
    cur = next(r for r in rows if r["is_current"]) if any(r["is_current"] for r in rows) else None
    best = rows[0]
    comfy = next((r for r in rows if r["p_no_addon"] >= COVER), None)

    coef, fit_plans = price_curve(cat, plan.category)
    g80 = float(np.quantile(month[:, 0] + (month[:, 1] if plan.social_gb == 0 else 0), COVER)) / MB_PER_GB
    s80 = float(np.quantile(month[:, 1], COVER)) / MB_PER_GB
    g_size = _size(g80)
    s_size = 0 if plan.social_gb == 0 else _size(s80)
    est = float(coef @ np.array([1, g_size, s_size, 0]))
    custom_plan = Plan(operator=plan.operator, name="custom", general_gb=g_size, social_gb=s_size, price_halala=max(int(est * 100), 1),
                       source_id="estimate", plan_id="custom", category=plan.category, cycle_days=30,
                       social_fallback_to_general=plan.social_fallback_to_general)
    cc = plan_costs(custom_plan, month, cat)
    custom = {"general_gb": g_size, "social_gb": s_size, "cycle_days": 30, "estimated_price_sar": round(est, 2),
              "expected_monthly_sar": round(float(cc["monthly_sar"].mean()), 2),
              "p_no_addon": round(float(1 - cc["needs_addon"].mean()), 3),
              "price_note": f"سعر تقديري من أسعار {len(fit_plans)} باقة لمشغّلك، والباقة مو متوفرة حاليًا"}

    actual = round(float(np.mean(spend)), 2) if spend else None
    saving = round(cur["expected_monthly_sar"] - best["expected_monthly_sar"], 2) if cur else None
    if cur and (best["is_current"] or saving < 5):
        verdict, text = "keep", "باقتك الحالية مناسبة لاستهلاكك. ما تحتاج تغيّر."
        # same cost, but the current plan often needs add-ons: say so, and name the plan that covers the month
        if (cur["p_no_addon"] < COVER and comfy and not comfy["is_current"]
                and comfy["expected_monthly_sar"] <= cur["expected_monthly_sar"] + 5):
            text = (f"تكلفة باقتك قريبة من الأوفر، لكنها تكفيك بدون إضافات في {cur['p_no_addon']:.0%} من الشهور بس. "
                    f"«{comfy['name']}» بتكلفة قريبة ({comfy['expected_monthly_sar']:g} ريال) وتكفيك بدون إضافات "
                    f"في {comfy['p_no_addon']:.0%}.")
    else:
        verdict = "switch"
        text = (f"باقة «{best['name']}» أوفر لك: متوسط تكلفتك الشهرية {best['expected_monthly_sar']:g} ريال "
                f"بدل {cur['expected_monthly_sar']:g} ريال (توفر نحو {saving:g} ريال شهريًا)." if cur else
                f"أوفر باقة لاستهلاكك: «{best['name']}».")
    return out | {"available": True, "verdict": verdict, "text": text, "current_expected": cur,
                  "actual_spend_per_cycle_sar": actual, "best_existing": best, "comfortable_existing": comfy,
                  "options": rows[:5], "custom": custom, "monthly_saving_sar": saving,
                  "caveat": "الحساب من أيامك الكاملة اللي ما نفد فيها الرصيد؛ لو كانت باقتك تنفد كثيرًا فاحتياجك الحقيقي أعلى قليلًا."}

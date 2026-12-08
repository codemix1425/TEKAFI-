"""Postpaid arithmetic. What is real and what is assumed:

REAL (configs/postpaid_catalog.yaml): plan prices (VAT included) and allowances from the operators'
official pages (collected 2026-12-07). Overage = the operator's real add-on prices (data/catalog).
FROM THE MODEL'S DATA: usage (synthetic), the bill forecast paths (the prepaid Monte Carlo demand paths).
ASSUMED / ILLUSTRATIVE (said on the page): which plan each synthetic customer has, the payment history
(synthetic, four behaviours), the risk score weights, the offer rules (no-interest installments,
for struggling payers only: move to prepaid paying the first recharge in full with the arrears in installments; essentials mode).
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import nnls

from takfi.catalog import MB_PER_GB, Catalog, Plan
from takfi.decision.plan_fit import COVER, MIN_ADDON_VALIDITY, _cheapest, sample_need
from takfi.generator.config import CONFIG_DIR

BEHAVIOURS = {"committed": "ملتزم", "forgetful": "ناسي", "struggling": "متعسّر", "evader": "متهرّب"}
MIX = {"committed": 0.72, "forgetful": 0.15, "struggling": 0.09, "evader": 0.04}  # assumed, operator view only
N_BILLS = 6


def load() -> tuple[dict, dict[str, list[Plan]]]:
    raw = yaml.safe_load((CONFIG_DIR / "postpaid_catalog.yaml").read_text(encoding="utf-8"))
    plans = {op: [Plan(operator=op, name=p["name"], general_gb=p["general_gb"], social_gb=p["social_gb"],
                       price_halala=int(round(p["price_sar"] * 100)), source_id=p["source"], plan_id=p["id"],
                       category="voice", cycle_days=30, social_fallback_to_general=True) for p in ps]
             for op, ps in raw["plans"].items()}
    return raw, plans


def seed_of(cid: str, salt: str = "") -> int:
    return zlib.crc32(f"{cid}|{salt}".encode())


# ------------------------------------------------------------------ the bill
def charges(plan: Plan, need: np.ndarray, cat: Catalog) -> dict:
    """Bill for every need sample (n, 2: general MB, social MB over the billing month).
    Social beyond its quota (or social not stated: quota 0) counts in general; general beyond the
    plan's quota is covered by the cheapest mix of the operator's data add-ons, billed on the invoice."""
    need = np.atleast_2d(np.asarray(need, float))
    g, s = need[:, 0], need[:, 1]
    s_over = np.zeros(len(need)) if plan.social_gb is None else np.maximum(s - plan.social_mb, 0)
    total = g + s_over
    short = np.zeros(len(need)) if plan.general_gb is None else np.maximum(total - plan.general_mb, 0)
    gb = np.ceil(short / MB_PER_GB - 1e-9).astype(int)
    addons = [a for a in cat.addons.values() if a.validity_days >= MIN_ADDON_VALIDITY]
    cost = _cheapest(addons, "general", int(gb.max(initial=0)))
    extra = cost[gb] / 100
    fee = plan.price_halala / 100
    return {"fee": fee, "extra": extra, "bill": fee + extra, "short_gb": short / MB_PER_GB, "over": short > 0}


def plan_row(p: Plan) -> dict:
    return {"id": p.plan_id, "name": p.name, "price_sar": p.price_halala / 100, "general_gb": p.general_gb,
            "social_gb": p.social_gb, "source": p.source_id}


# ------------------------------------------------------------------ which plan fits
def price_curve(plans: list[Plan]) -> tuple[np.ndarray, int]:
    ps = [p for p in plans if p.general_gb is not None]
    X = np.array([[1, p.general_gb, p.social_gb or 0, 1 if p.social_gb is None else 0] for p in ps], float)
    y = np.array([p.price_halala / 100 for p in ps])
    coef, _ = nnls(X, y)
    return coef, len(ps)


def fit(plans: list[Plan], cat: Catalog, days: np.ndarray, current: Plan, prepaid: dict | None = None, seed: int = 0) -> dict:
    """Same method as prepaid plan_fit: 30-day need from blocks of the customer's full days, then the
    expected bill of every postpaid plan of the operator, the cheapest, the comfortable one (no
    overage in >= 80% of months), and
    what the same usage costs on the best prepaid plan (from prepaid plan_fit)."""
    month = sample_need(days, 30, np.random.default_rng(seed))
    need = {k: {"p50": round(float(np.quantile(month[:, i], 0.5)) / MB_PER_GB, 1),
                "p80": round(float(np.quantile(month[:, i], COVER)) / MB_PER_GB, 1)} for i, k in enumerate(("general", "social"))}
    rows = []
    for p in plans:
        c = charges(p, month, cat)
        rows.append(plan_row(p) | {"expected_monthly_sar": round(float(c["bill"].mean()), 2),
                                   "p_no_overage": round(float(1 - c["over"].mean()), 3), "is_current": p.plan_id == current.plan_id})
    rows.sort(key=lambda r: (r["expected_monthly_sar"], -r["p_no_overage"]))
    cur = next(r for r in rows if r["is_current"])
    best = rows[0]
    comfy = next((r for r in rows if r["p_no_overage"] >= COVER), rows[-1])
    # no custom-sized plan for postpaid (team decision 2026-12-08): only the operator's real plans
    saving = round(cur["expected_monthly_sar"] - best["expected_monthly_sar"], 2)
    if best["is_current"] or saving < 5:
        verdict, text = "keep", "باقتك الحالية مناسبة لاستهلاكك."
        # same cost, but the current plan often goes over: say so (same rule as prepaid plan_fit)
        if cur["p_no_overage"] < COVER and not comfy["is_current"] and comfy["p_no_overage"] >= COVER \
                and comfy["expected_monthly_sar"] <= cur["expected_monthly_sar"] + 5:
            text = (f"متوسط فاتورتك قريب من الأوفر، لكن باقتك تتجاوز في {1 - cur['p_no_overage']:.0%} من الشهور. "
                    f"«{comfy['name']}» بمتوسط قريب ({comfy['expected_monthly_sar']:g} ريال) وبدون تجاوز "
                    f"في {comfy['p_no_overage']:.0%}.")
    else:
        verdict = "switch"
        # "average month" (all the customer's full days), not this month's bill shown at the top of the page
        text = (f"«{best['name']}» أوفر لك: متوسط فاتورتك الشهرية {best['expected_monthly_sar']:g} ريال بدل "
                f"{cur['expected_monthly_sar']:g} ريال (توفر نحو {saving:g} ريال شهريًا).")
    pre = None
    if prepaid and prepaid.get("available"):
        b = prepaid["comfortable_existing"] or prepaid["best_existing"]
        pre = {"name": b["name"], "expected_monthly_sar": b["expected_monthly_sar"], "p_no_addon": b["p_no_addon"],
               "cycle_days": b["cycle_days"], "price_sar": b["price_sar"],
               "saving_vs_current_sar": round(cur["expected_monthly_sar"] - b["expected_monthly_sar"], 2)}
    return {"available": True, "need_per_30_days_gb": need, "observed_days": int(len(days)), "verdict": verdict, "text": text,
            "current_expected": cur, "best_existing": best, "comfortable_existing": comfy, "options": rows,
            "monthly_saving_sar": saving, "prepaid_alternative": pre,
            "caveat": "من أيامك الكاملة في البيانات؛ أسعار الباقات من مواقع المشغّلين الرسمية (7 ديسمبر 2026)، والتجاوز بأسعار إضافات المشغّل."}


# ------------------------------------------------------------------ payments (synthetic)
def payments(amounts: list[float], bill_dates: list, today, behaviour: str, autopay: bool, due_days: int, rng: np.random.Generator) -> list[dict]:
    """Synthetic payment history for one customer (oldest first). Rules (assumed, declared):
    committed: pays in full within 0-3 days (autopay: on the due date);
    forgetful: pays in full, about 1 bill in 3 is 12-25 days late;
    struggling: normal, then the last three bills 8 / 22 / 40 days late with 100% / 60% / 0% paid;
    evader: never pays."""
    out = []
    n = sum(d + pd.Timedelta(days=due_days) <= today for d in bill_dates)  # bills already due
    for i, (amt, d) in enumerate(zip(amounts, bill_dates)):
        due = d + pd.Timedelta(days=due_days)
        late, share = 0, 1.0
        if behaviour == "committed":
            late = 0 if autopay else int(rng.integers(0, 4))
        elif behaviour == "forgetful":
            late = int(rng.integers(12, 26)) if rng.random() < 0.35 else int(rng.integers(0, 6))
        elif behaviour == "struggling":
            k = i - (n - 3)  # the last three DUE bills
            late, share = ((8, 1.0), (22, 0.6), (40, 0.0))[k] if 0 <= k < 3 else (int(rng.integers(0, 5)), 1.0)
        elif behaviour == "evader":
            late, share = 999, 0.0
        paid_at = due + pd.Timedelta(days=late)
        if due > today:  # not due yet
            status, paid, paid_at, days_late = "not_due", 0.0, None, 0
        elif paid_at > today or share == 0:
            status, paid, paid_at, days_late = "unpaid", 0.0, None, int((today - due).days)
        else:
            paid = round(amt * share, 2)
            status = "partial" if share < 1 else "late" if late > 3 else "paid"
            days_late = late
        out.append({"bill_date": d, "due": due, "amount": round(float(amt), 2), "paid": paid, "paid_at": paid_at,
                    "days_late": days_late, "status": status})
    return out


STATUS_AR = {"paid": "مدفوعة", "late": "مدفوعة متأخرة", "partial": "مدفوعة جزئيًا", "unpaid": "غير مدفوعة", "not_due": "لم يحن موعدها"}


def outstanding(pay: list[dict]) -> float:
    return round(sum(b["amount"] - b["paid"] for b in pay if b["status"] != "not_due"), 2)


# ------------------------------------------------------------------ early warning (illustrative score)
def risk(pay: list[dict], tenure_days: float, autopay: bool, bill_ratio: float | None, usage_drop: bool) -> dict:
    """Transparent points (no trained model: the payment data is synthetic, a model would only learn
    our own assumptions). Score 0-100; segment by simple rules; one recommended action."""
    due = [b for b in pay if b["status"] != "not_due"]
    last3 = due[-3:]
    pts, why = 0, []
    add = lambda p, t: (why.append({"text": t, "points": p}), p)[1]
    if last3:
        avg = float(np.mean([b["days_late"] for b in last3]))
        if avg > 30: pts += add(45, f"متوسط التأخير آخر 3 فواتير {avg:.0f} يوم")
        elif avg > 15: pts += add(30, f"متوسط التأخير آخر 3 فواتير {avg:.0f} يوم")
        elif avg > 5: pts += add(15, f"متوسط التأخير آخر 3 فواتير {avg:.0f} يوم")
        if len(last3) == 3 and last3[-1]["days_late"] - last3[0]["days_late"] >= 10:
            pts += add(15, "التأخير يزيد من فاتورة لفاتورة")
        partial = sum(b["status"] in ("partial", "unpaid") for b in last3)
        if partial: pts += add(min(10 * partial, 30), {1: "فاتورة غير مدفوعة بالكامل", 2: "فاتورتين غير مدفوعتين بالكامل"}.get(partial, f"{partial} فواتير غير مدفوعة بالكامل"))
    if due and not any(b["paid"] > 0 for b in due):
        pts += add(25, "ما سدّد أي فاتورة من بداية اشتراكه")
    owed = outstanding(pay)
    fee = pay[-1]["amount"] if pay else 0
    if owed > 0 and owed >= 0.9 * fee: pts += add(15, f"متأخرات {owed:g} ريال")
    if bill_ratio and bill_ratio >= 1.3: pts += add(10, f"فاتورة هالشهر المتوقعة أعلى بـ{(bill_ratio - 1):.0%} من المعتاد")
    if usage_drop: pts += add(5, "تغيّر مفاجئ في الاستهلاك (CUSUM)")
    if tenure_days < 120: pts += add(15, f"اشتراك جديد ({tenure_days:.0f} يوم)")
    elif tenure_days > 730: pts += add(-10, "عميل قديم (أكثر من سنتين)")
    if autopay: pts += add(-10, "مفعّل الدفع التلقائي")
    score = int(max(0, min(100, pts)))
    paid_any = any(b["paid"] > 0 for b in due)
    if due and not paid_any and tenure_days < 150:
        seg = "evader"
    elif owed > 0 and tenure_days >= 150 and (any(b["status"] == "partial" for b in last3)
                                              or sum(b["status"] in ("partial", "unpaid") for b in last3) >= 2):
        seg = "struggling"
    elif any(b["days_late"] > 7 for b in due):
        seg = "forgetful"
    else:
        seg = "committed"
    action = {"committed": "لا شيء: شكرًا على التزامك",
              "forgetful": "تذكير قبل الاستحقاق بيومين + اقتراح الدفع التلقائي",
              "struggling": "عرض تقسيط بدون فوائد أو باقة أصغر أو التحويل لمسبق الدفع، قبل أي إيقاف",
              "evader": "تقييد مبكر للخدمات غير الأساسية + طلب سداد"}[seg]
    level = "high" if score >= 50 else "medium" if score >= 25 else "low"
    return {"score": score, "level": level, "segment": seg, "segment_ar": BEHAVIOURS[seg], "reasons": why, "action": action,
            "note": "مؤشر توضيحي: بطاقة نقاط معلنة على سجل دفع اصطناعي، وليس نموذجًا مدرّبًا."}


# ------------------------------------------------------------------ offers for overdue amounts
INSTALLMENT_CAP = 0.25  # assumed: an installment of at most 25% of the usual bill is affordable
DEDUCT_SHARES = (0.25, 0.20, 0.15)  # share of the overdue amount added to each prepaid recharge (team decision)
# suggested discount on the prepaid plan, growing with consecutive recharges (from, to, discount, bonus data/minutes)
DISCOUNT_TIERS = ((1, 1, 0.05, False), (2, 3, 0.10, False), (4, None, 0.15, True))


def offers(owed: float, fee: float, usual: float, cheaper: dict | None, prepaid: dict | None, cfg: dict,
           segment: str = "") -> dict:
    """Installments without interest (the shortest whose installment is <= 25% of the usual bill),
    a smaller plan + installments (the plan saving pays part of it), essentials mode, and, for a
    struggling payer only, moving to prepaid instead of suspension: the first recharge is paid in
    full and the overdue amount is split into interest-free monthly installments."""
    if owed <= 0:
        return {"available": False}
    owed, fee, usual = float(owed), float(fee), float(usual or fee)
    capacity = fee + INSTALLMENT_CAP * usual
    inst = []
    for n in cfg["installment_months"]:
        m = owed / n
        inst.append({"months": n, "installment_sar": round(m, 2), "monthly_total_sar": round(fee + m, 2),
                     "affordable": bool(fee + m <= capacity + 0.01)})
    rec = next((x for x in inst if x["affordable"]), None)
    for x in inst:
        x["recommended"] = x is rec
    combo = None
    if cheaper and cheaper["expected_monthly_sar"] < fee - 1:
        new_fee = cheaper["expected_monthly_sar"]
        n = next((n for n in cfg["installment_months"] if new_fee + owed / n <= capacity + 0.01), cfg["installment_months"][-1])
        combo = {"plan": cheaper["name"], "plan_monthly_sar": new_fee, "months": n, "installment_sar": round(owed / n, 2),
                 "monthly_total_sar": round(new_fee + owed / n, 2), "saving_on_plan_sar": round(fee - new_fee, 2)}
    convert = None
    if prepaid and segment == "struggling":  # a suggestion for struggling payers only
        # prepaid now; each recharge adds a deduction of 15-25% of the overdue amount until it is paid off
        # (the largest share that stays within the affordable installment). The plan discount grows with
        # consecutive recharges (suggested): it rewards staying, and a missed recharge restarts it.
        price, cycle = float(prepaid["price_sar"]), int(prepaid["cycle_days"])
        share = next((s for s in DEDUCT_SHARES if owed * s <= INSTALLMENT_CAP * usual + 0.01), DEDUCT_SHARES[-1])
        ded = round(owed * share, 2)
        n = math.ceil(round(1 / share, 6))
        last = round(owed - ded * (n - 1), 2)
        tiers = [{"from": a, "to": b, "discount_pct": round(d * 100), "bonus": bonus, "price_sar": round(price * (1 - d), 2)}
                 for a, b, d, bonus in DISCOUNT_TIERS]
        disc = lambda i: next(x for x in tiers if i >= x["from"] and (x["to"] is None or i <= x["to"]))["price_sar"]
        schedule = [{"recharge": i, "plan_sar": disc(i), "deduction_sar": ded if i < n else last,
                     "total_sar": round(disc(i) + (ded if i < n else last), 2)} for i in range(1, n + 1)]
        convert = {"prepaid_plan": prepaid["name"], "price_sar": round(price, 2), "cycle_days": cycle,
                   "discount_tiers": tiers, "discount_is_suggested": True,
                   "deduction_share": share, "deduction_sar": ded, "recharges": n, "last_deduction_sar": last,
                   "schedule": schedule, "per_recharge_total_sar": schedule[0]["total_sar"],
                   "after_sar": tiers[-1]["price_sar"],
                   "keeps": "نفس الرقم، بدون إيقاف وبدون عقد"}
    essentials = {"days": cfg["essentials_days"], "apps": ["واتساب (نص)", "الخرائط", "تطبيقات البنوك", "أبشر وتوكلنا"],
                  "text": f"بدل الإيقاف: {cfg['essentials_days']} أيام نت محدود للأساسيات، عشان تقدر تسدد وترتب أمورك."}
    steps = [(0, "تاريخ الاستحقاق"), (3, "تذكير ودّي"), (7, "عرض التقسيط بدون فوائد"),
             (14, f"وضع الأساسيات {cfg['essentials_days']} أيام بدل الإيقاف")] + \
            ([(21, "اقتراح التحويل لمسبق الدفع بنفس الرقم")] if convert else []) + \
            [(30, "الإيقاف فقط لو رُفضت كل الخيارات")]
    return {"available": True, "owed_sar": owed, "capacity_sar": round(capacity, 2), "installments": inst,
            "recommended_months": rec["months"] if rec else None, "smaller_plan": combo, "convert_to_prepaid": convert,
            "essentials": essentials, "path_instead_of_suspension": [{"day": d, "step": s} for d, s in steps],
            "rule": f"القسط المناسب: ما يزيد عن {INSTALLMENT_CAP:.0%} من فاتورتك المعتادة ({usual:g} ريال)",
            "note": "عروض توضيحية بدون فوائد. التحويل لمسبق الدفع اقتراح للمتعسّرين فقط: مع كل دفعة يُستقطع 15–25% من المتأخرات لين تخلص، وخصم مقترح يزيد مع الدفع المتواصل: 5% ثم 10% ثم 15% + مكافأة (قرار الفريق)."}

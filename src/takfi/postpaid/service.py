"""Postpaid answers for the API and the static site, built on the prepaid Store (read only).

Customers: the same TEST customers' synthetic usage (never used to train anything), treated as
postpaid lines at the same demo clock. The billing month = the customer's current cycle.
- bill forecast: the SAME Monte Carlo demand paths as prepaid (Store._paths, strategy chosen on
  validation): usage so far (arrived records) + each path's future usage -> bill of each path
  (plan fee + overage covered by the operator's real add-ons, core.charges)
- plan fit: core.fit (same block bootstrap as prepaid plan_fit) on the real postpaid plans
- payments, risk score, offers: synthetic and illustrative (core.py says which rules)
- operator view: a quick projection for every customer (last-7-day rate x 30 days) -> bill
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from takfi.catalog import MB_PER_GB
from takfi.decision import plan_fit
from takfi.postpaid import core

N_SIMS = 300
QUANTILES = list(range(0, 101, 5))
PREPAID_CAST = {"C00353", "C00119", "C00094", "C00404", "C00103", "C00129"}  # the prepaid demo customers
# demo cast: (usage scenario, name, plan sizing, payment behaviour, autopay)
CAST = [("persistent_increase", "خالد", "tight", "committed", True),
        ("stable", "منى", "big", "committed", True),
        ("weekly_peak", "يوسف", "fit", "committed", False),
        ("high_stable", "هند", "fit", "forgetful", False),
        ("sudden_drop", "ماجد", "fit", "struggling", False),
        ("new_customer", "تركي", "fit", "evader", False)]
STORY = {"خالد": "استهلاكه زاد هالشهر: فاتورة أعلى من المعتاد", "منى": "باقتها أكبر بكثير من حاجتها",
         "يوسف": "ملتزم وباقته مناسبة", "هند": "تنسى السداد أحيانًا", "ماجد": "متعسّر: عليه متأخرات",
         "تركي": "اشتراك جديد وما سدّد"}
_iso = lambda x: None if x is None or pd.isna(x) else pd.Timestamp(x).isoformat()


class PostpaidStore:
    def __init__(self, store):
        self.s = store
        self.cfg, self.catalog = core.load()
        self.ids = store.ids
        self.names: dict[str, str] = {}
        self.plan, self.behaviour, self.autopay = {}, {}, {}
        rows = store.snaps.loc[[(c, store.at_for(c, None)) for c in self.ids]].reset_index().set_index("customer_id")
        self.snap = rows
        for cid in self.ids:  # everyone: an assigned plan (assumed) and a payment behaviour (synthetic)
            rng = np.random.default_rng(core.seed_of(cid, "assign"))
            need = self._month_need(cid) * float(np.exp(rng.normal(0.1, 0.35)))
            self.plan[cid] = self._cheapest_fitting(cid, need)
            self.behaviour[cid] = str(rng.choice(list(core.MIX), p=list(core.MIX.values())))
            self.autopay[cid] = bool(rng.random() < 0.35) and self.behaviour[cid] == "committed"
        self.cast = self._choose_cast()
        self._pay = {cid: self._payments(cid) for cid in self.ids}

    # ------------------------------------------------------------ setup
    def _month_need(self, cid: str, days: int = 28) -> np.ndarray:
        """(general, social) MB per 30 days at the last-`days` average rate (per 6-hour period x 4 x 30)."""
        r = self.snap.loc[cid]
        g = r[f"general_avg_{days}d_mb"] if pd.notna(r[f"general_avg_{days}d_mb"]) else r.general_avg_7d_mb
        s = r[f"social_avg_{days}d_mb"] if pd.notna(r[f"social_avg_{days}d_mb"]) else r.social_avg_7d_mb
        return np.array([float(g or 0) * 120, float(s or 0) * 120])

    def _cat(self, cid):
        return self.s.cats[self.s.operator[cid]]

    def _cheapest_fitting(self, cid: str, need: np.ndarray):
        plans = self.catalog[self.s.operator[cid]]
        ok = [p for p in plans if not core.charges(p, need, self._cat(cid))["over"][0]]
        return min(ok, key=lambda p: p.price_halala) if ok else plans[-1]

    def _days(self, cid: str, t) -> np.ndarray:
        return plan_fit.usage_days(self.s.rec[cid], t, True)

    def _choose_cast(self) -> list[str]:
        from takfi.generator.run import OUTPUT_DIR  # the scenario only picks the demo cast; never shown
        truth = pd.read_parquet(OUTPUT_DIR / self.s.name / "p1" / "model_table_test.parquet",
                                columns=["customer_id", "scenario"]).drop_duplicates("customer_id")
        out = []
        c3 = self.s.cycles[self.s.cycles.cycle_index == 3].set_index("customer_id")
        for scen, name, sizing, beh, auto in CAST:
            for cid in truth[truth.scenario == scen].customer_id.sort_values():
                if cid in PREPAID_CAST or cid in out or cid not in c3.index:
                    continue
                c = c3.loc[cid]
                if not (c.cycle_start + pd.Timedelta(days=7) <= self.s.clock <= c.renewal_date - pd.Timedelta(days=5)):
                    continue
                t = self.s.at_for(cid, None)
                days = self._days(cid, t)
                if len(days) < 10:
                    continue
                plan = self._size_plan(cid, days, sizing)
                if plan is None:
                    continue
                self.plan[cid], self.behaviour[cid], self.autopay[cid], self.names[cid] = plan, beh, auto, name
                out.append(cid)
                break
        return out

    def _size_plan(self, cid: str, days: np.ndarray, sizing: str):
        plans, cat = self.catalog[self.s.operator[cid]], self._cat(cid)
        month = plan_fit.sample_need(days, 30, np.random.default_rng(7))
        tot = float(np.median(month.sum(axis=1)))
        if sizing == "tight":  # a plan a little too small: overage this month
            ok = [p for p in plans if p.general_gb is not None and p.general_mb < 0.8 * tot and p.general_mb > 0.35 * tot]
            return max(ok, key=lambda p: p.general_gb) if ok else None
        if sizing == "big":  # far more than needed
            ok = [p for p in plans if p.general_gb is not None and p.general_mb >= 3 * tot]
            return min(ok, key=lambda p: p.price_halala) if ok else None
        ok = [p for p in plans if (1 - core.charges(p, month, cat)["over"].mean()) >= 0.9]
        return min(ok, key=lambda p: p.price_halala) if ok else None

    # ------------------------------------------------------------ payments
    def _tenure(self, cid: str) -> float:
        if self.behaviour[cid] == "evader":
            return float(45 + core.seed_of(cid, "ten") % 60)
        return float(self.s.tenure[cid]) + 60

    def _payments(self, cid: str) -> list[dict]:
        t = self.s.at_for(cid, None)
        cyc = self.s._cycle(cid, t)
        n = 2 if self.behaviour[cid] == "evader" else core.N_BILLS
        dates = [cyc.cycle_start - pd.Timedelta(days=30 * k) for k in range(n)][::-1]
        rng = np.random.default_rng(core.seed_of(cid, "pay"))
        # past months: the customer's own completed cycles (usage scaled to 30 days); months before
        # the data starts repeat the earliest one with a little noise
        done = self.s.cycles[(self.s.cycles.customer_id == cid) & (self.s.cycles.renewal_date <= t)].sort_values("cycle_start")
        r = self.s.rec[cid]
        real = []
        for c in done.itertuples():
            x = r[(r.period_start >= c.cycle_start) & (r.period_start < c.renewal_date)]
            k = 30 / max((c.renewal_date - c.cycle_start).days, 1)
            real.append(np.array([x.general_used_mb.fillna(0).sum(), x.social_used_mb.fillna(0).sum()]) * k)
        if not real:
            real = [self._month_need(cid)]
        needs = [real[0] * float(np.exp(rng.normal(0, 0.1))) for _ in range(max(n - len(real), 0))] + real
        needs = np.array(needs[-n:])
        if self.behaviour[cid] == "struggling" and n >= 4:
            needs[-4] *= 1.6  # a bill shock came before the trouble
        amounts = core.charges(self.plan[cid], needs, self._cat(cid))["bill"]
        return core.payments(list(amounts), dates, t, self.behaviour[cid], self.autopay[cid], self.cfg["due_days"], rng)

    # ------------------------------------------------------------ bill forecast
    @lru_cache(maxsize=256)
    def bill(self, cid: str) -> dict:
        s, plan, cat = self.s, self.plan[cid], self._cat(cid)
        t = s.at_for(cid, None)
        cyc = s._cycle(cid, t)
        r = s.rec[cid]
        got = r[(r.period_start >= cyc.cycle_start) & (r.period_start < t) & (r.record_available_at <= t).fillna(False)]
        used = np.array([got.general_used_mb.fillna(0).sum(), got.social_used_mb.fillna(0).sum()])
        rr = self.snap.loc[cid]
        counted = used[0] + (0 if plan.social_gb is None else max(used[1] - plan.social_mb, 0))
        rate = (float(rr.general_avg_7d_mb or 0) + (float(rr.social_avg_7d_mb or 0) if plan.social_gb == 0 else 0)) * 4 / MB_PER_GB
        out = {"quota_gb": plan.general_gb, "social_quota_gb": plan.social_gb, "counted_gb": round(counted / MB_PER_GB, 2),
               "rate_gb_per_day": round(rate, 2),
               "bill_date": _iso(cyc.renewal_date), "cycle_start": _iso(cyc.cycle_start), "at": _iso(t),
               "days_left": round((cyc.renewal_date - t) / pd.Timedelta(days=1), 1),
               "used_gb": {"general": round(used[0] / MB_PER_GB, 2), "social": round(used[1] / MB_PER_GB, 2)},
               "fee_sar": plan.price_halala / 100, "method": f"monte_carlo/{s.strategy} · {N_SIMS} مسار"}
        ctx, renewal, d = s._paths(cid, t, N_SIMS)
        if d is None:
            return out | {"available": False, "reason": "سجل الاستهلاك قصير"}
        paths = d[0]
        need = used[None, :] + paths.sum(axis=1)
        c = core.charges(plan, need, cat)
        bills = c["bill"]
        # when the plan's data runs out on each path
        g = used[0] + np.cumsum(paths[:, :, 0], axis=1)
        so = np.zeros_like(g) if plan.social_gb is None else np.maximum(used[1] + np.cumsum(paths[:, :, 1], axis=1) - plan.social_mb, 0)
        exceed = None
        already = plan.general_gb is not None and used[0] + (0 if plan.social_gb is None else max(used[1] - plan.social_mb, 0)) >= plan.general_mb
        if plan.general_gb is not None and not already:
            hit = (g + so) >= plan.general_mb
            k = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
            if (k >= 0).mean() >= 0.5:
                times = ctx.times
                med = int(np.quantile(k[k >= 0], 0.5, method="inverted_cdf")) if (k >= 0).any() else None
                exceed = _iso(pd.Timestamp(times[med]) + pd.Timedelta(hours=6)) if med is not None else None
        # what the forecast expects from now to the bill (data counted against the plan), per path
        counted_now = used[0] + (0 if plan.social_gb is None else max(used[1] - plan.social_mb, 0))
        s_tot = need[:, 1]
        counted_end = need[:, 0] + (0 if plan.social_gb is None else np.maximum(s_tot - plan.social_mb, 0))
        future = float(np.median(counted_end - counted_now)) / MB_PER_GB
        hist = self.history_bills(cid)
        avg3 = float(np.mean([b["amount"] for b in hist[-4:-1]])) if len(hist) >= 2 else None
        q = {k: round(float(np.quantile(bills, v)), 2) for k, v in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))}
        return out | {"available": True, "bill_sar": q, "future_gb_p50": round(future, 1),
                      "future_rate_gb_per_day": round(future / max(out["days_left"], 0.25), 2), "overage_sar_p50": round(float(np.quantile(c["extra"], 0.5)), 2),
                      "p_overage": round(float(c["over"].mean()), 3), "exceed_date": exceed, "already_exceeded": bool(already),
                      "quantiles": [round(float(np.quantile(bills, v / 100)), 2) for v in QUANTILES],
                      # exact share of the simulated bills above each cap the page offers (fee + 0/25/50/100)
                      "p_above_cap": {str(x): round(float((np.asarray(bills) > plan.price_halala / 100 + x + 1e-6).mean()), 3)
                                      for x in (0, 25, 50, 100)},
                      "usual_bill_sar": round(avg3, 2) if avg3 else None,
                      "vs_usual": round(q["p50"] / avg3, 2) if avg3 else None}

    def history_bills(self, cid: str) -> list[dict]:
        return self._pay[cid]

    def why(self, cid: str, b: dict) -> list[str]:
        """The reasons explain the SAME forecast that gives the bill: expected use until the bill
        (Monte Carlo, from the customer's recent days) against what is left of the plan; then the
        last month, and a recent change that could move the bill either way."""
        r, plan = self.snap.loc[cid], self.plan[cid]
        out = []
        over = b.get("available") and b["p_overage"] >= 0.3
        if b.get("available") and plan.general_gb is not None:
            left = max(plan.general_gb - b["counted_gb"], 0)
            fut, rate = b["future_gb_p50"], b["future_rate_gb_per_day"]
            if fut > left:
                out.append(f"المتوقع إنك تستخدم نحو {fut:.1f} GB لين الفاتورة (قرابة {rate:.1f} GB باليوم حسب أيامك الأخيرة)، "
                           f"والباقي من باقتك {left:.1f} GB بس: الفرق ينحسب تجاوز")
            else:
                out.append(f"المتوقع إنك تستخدم نحو {fut:.1f} GB لين الفاتورة، والباقي من باقتك {left:.1f} GB: تكفيك")
        w = self._wrap(cid, self.s.at_for(cid, None), self._pay[cid])
        if w.get("available") and plan.general_gb is not None:
            counted = w["general_gb"] + (0 if plan.social_gb is None else max(w["social_gb"] - plan.social_gb, 0))
            if counted > plan.general_gb:
                out.append(f"الشهر الماضي انحسب عليك {counted:.1f} GB وباقتك {plan.general_gb} GB" +
                           ("، وحسب أيامك الأخيرة المتوقع إنك ترجع لنفس المستوى" if over else ""))
        # a recent change is a reason only when it points the same way as the forecast
        ratio = r.ratio_3d_prev11d
        if over and pd.notna(ratio) and ratio >= 1.25:
            out.append(f"آخر 3 أيام استهلاكك أعلى بـ{ratio - 1:.0%} من الأيام اللي قبلها")
        elif not over and pd.notna(ratio) and ratio <= 0.7:
            out.append(f"آخر 3 أيام استهلاكك أقل بـ{1 - ratio:.0%} من الأيام اللي قبلها")
        if plan.social_gb == 0:
            out.append("السوشيال في باقتك محسوب من البيانات العامة")
        elif plan.social_gb and b.get("available") and b["used_gb"]["social"] > plan.social_gb * 0.8:
            out.append("السوشيال قرب يخلص، والزايد عنه ينخصم من بياناتك العامة")
        if b.get("vs_usual") and b["vs_usual"] >= 1.2:
            out.append(f"فاتورتك المتوقعة أعلى بـ{b['vs_usual'] - 1:.0%} من متوسط آخر 3 فواتير")
        return out or ["استهلاكك قريب من معدلك المعتاد"]

    # ------------------------------------------------------------ the customer page (one answer)
    def customers(self) -> list[dict]:
        out = []
        for cid in self.cast:
            b = self.bill(cid)
            rk = self._risk(cid, b)
            out.append({"customer_id": cid, "persona": self.names[cid], "story": STORY[self.names[cid]],
                        "operator": self.s.operator[cid], "plan": self.plan[cid].name,
                        "bill_p50": b.get("bill_sar", {}).get("p50"), "fee": self.plan[cid].price_halala / 100,
                        "risk_level": rk["level"], "segment_ar": rk["segment_ar"]})
        return out

    def _risk(self, cid: str, b: dict | None = None) -> dict:
        r = self.snap.loc[cid]
        drop = bool(pd.notna(r.cusum_down_3d) and r.cusum_down_3d > 3) or bool(pd.notna(r.ratio_3d_prev11d) and r.ratio_3d_prev11d < 0.6)
        ratio = b.get("vs_usual") if b else None
        return core.risk(self._pay[cid], self._tenure(cid), self.autopay[cid], ratio, drop)

    @lru_cache(maxsize=64)
    def customer(self, cid: str) -> dict:
        if cid not in self.plan:
            raise KeyError(cid)
        s, plan = self.s, self.plan[cid]
        t = s.at_for(cid, None)
        b = self.bill(cid)
        days = self._days(cid, t)
        pre = s.plans(cid)  # prepaid plan fit of the same usage (prepaid catalog)
        fit = core.fit(self.catalog[s.operator[cid]], self._cat(cid), days, plan, pre) if len(days) >= plan_fit.MIN_DAYS \
            else {"available": False, "reason": "نحتاج 7 أيام كاملة على الأقل"}
        pay = self._pay[cid]
        owed = core.outstanding(pay)
        due = [x for x in pay if x["status"] != "not_due"]
        paid3 = [x["paid"] for x in due[-3:]]
        avg_paid = float(np.mean(paid3)) if paid3 else 0.0
        usual = float(np.median([x["amount"] for x in pay])) if pay else plan.price_halala / 100
        cheaper = None
        if fit.get("available"):
            cands = [o for o in fit["options"] if o["expected_monthly_sar"] < plan.price_halala / 100 - 1]
            cheaper = min(cands, key=lambda o: o["expected_monthly_sar"]) if cands else None
        prepaid_alt = fit.get("prepaid_alternative") if fit.get("available") else None
        rk = self._risk(cid, b)
        if rk["segment"] != "struggling" and fit.get("available"):  # prepaid is suggested to struggling payers only
            fit = fit | {"prepaid_alternative": None}
        off = core.offers(owed, plan.price_halala / 100, usual, cheaper, prepaid_alt, self.cfg["offers"], rk["segment"]) \
            if rk["segment"] != "evader" else {"available": owed > 0, "evader": True, "owed_sar": owed,
                                               "text": "عليك فواتير ما سدّدتها. سدّدها الحين عشان ما تتقيد خدماتك."}
        hist = s.history(cid)
        fc = s.forecast(cid)
        wrap = self._wrap(cid, t, pay)
        return {"customer_id": cid, "persona": self.names.get(cid, ""), "story": STORY.get(self.names.get(cid, ""), ""),
                "operator": s.operator[cid], "plan": core.plan_row(plan), "autopay": self.autopay[cid],
                "tenure_days": round(self._tenure(cid)), "bill": b, "why": self.why(cid, b), "fit": fit,
                "payments": {"bills": [self._bill_json(x) for x in pay], "outstanding_sar": owed,
                             "avg_paid_last3_sar": round(avg_paid, 2)},
                "risk": rk, "offers": off, "wrap": wrap,
                "chart": {"history": hist, "fan": fc.get("daily_fan_mb", []) if fc.get("available") else []},
                "assumptions": ["أسعار الباقات حقيقية من مواقع المشغّلين (7 ديسمبر 2026) وتشمل الضريبة",
                                "التجاوز يُحسب بأرخص إضافات بيانات المشغّل نفسه",
                                "الاستهلاك اصطناعي، والباقة الحالية لكل عميل مُسندة لأغراض العرض",
                                "سجل الدفع اصطناعي، ومؤشر خطر السداد توضيحي",
                                "عروض السداد توضيحية بدون فوائد. التحويل لمسبق الدفع اقتراح للمتعسّرين فقط: يُستقطع 15–25% من المتأخرات مع كل دفعة لين تخلص، وخصم مقترح يزيد مع الدفع المتواصل 5% ثم 10% ثم 15% + مكافأة (قرار الفريق)"]}

    @staticmethod
    def _bill_json(x: dict) -> dict:
        return {"bill_date": _iso(x["bill_date"]), "due": _iso(x["due"]), "amount": x["amount"], "paid": x["paid"],
                "paid_at": _iso(x["paid_at"]), "days_late": x["days_late"], "status": x["status"], "status_ar": core.STATUS_AR[x["status"]]}

    def _wrap(self, cid: str, t, pay: list[dict]) -> dict:
        """Last completed month: usage, peak day, and its bill."""
        c = self.s.cycles[(self.s.cycles.customer_id == cid) & (self.s.cycles.renewal_date <= t)]
        if c.empty:
            return {"available": False}
        last = c.sort_values("cycle_start").iloc[-1]
        r = self.s.rec[cid]
        r = r[(r.period_start >= last.cycle_start) & (r.period_start < last.renewal_date)]
        day = (r.general_used_mb.fillna(0) + r.social_used_mb.fillna(0)).groupby(r.period_start.dt.floor("D")).sum()
        if day.empty:
            return {"available": False}
        prev = pay  # the latest bill is the one for this completed month
        return {"available": True, "from": _iso(last.cycle_start), "to": _iso(last.renewal_date),
                "total_gb": round(float(day.sum()) / MB_PER_GB, 1),
                "general_gb": round(float(r.general_used_mb.fillna(0).sum()) / MB_PER_GB, 1),
                "social_gb": round(float(r.social_used_mb.fillna(0).sum()) / MB_PER_GB, 1),
                "social_share": round(float(r.social_used_mb.fillna(0).sum() / max(day.sum(), 1)), 2),
                "avg_gb_per_day": round(float(day.mean()) / MB_PER_GB, 2), "peak_day": _iso(day.idxmax()),
                "peak_gb": round(float(day.max()) / MB_PER_GB, 2),
                "days_above_avg": int((day > day.mean() * 1.3).sum()),
                "bill_sar": prev[-1]["amount"] if prev else None}


    # ------------------------------------------------------------ operator
    @lru_cache(maxsize=1)
    def operator(self) -> dict:
        ratio, extra, rows = [], 0.0, []
        for cid in self.ids:
            plan = self.plan[cid]
            ch = core.charges(plan, self._month_need(cid, 7), self._cat(cid))
            ratio.append(float(ch["bill"][0]) / (plan.price_halala / 100))
            extra += float(ch["extra"][0])
            rk = self._risk(cid)
            owed = core.outstanding(self._pay[cid])
            rows.append({"customer_id": cid, "persona": self.names.get(cid, ""), "operator": self.s.operator[cid],
                         "plan": plan.name, "score": rk["score"], "level": rk["level"], "segment": rk["segment"],
                         "segment_ar": rk["segment_ar"], "owed_sar": owed, "action": rk["action"],
                         "top_reason": rk["reasons"][0]["text"] if rk["reasons"] else ""})
        ratio = np.array(ratio)
        bins = [(0, 1.0001, "بدون تجاوز"), (1.0001, 1.2, "تجاوز حتى 20%"), (1.2, 1.5, "20% إلى 50%"), (1.5, 99, "أكثر من 50%")]
        shock = [{"label": l, "customers": int(((ratio >= a) & (ratio < b)).sum())} for a, b, l in bins]
        df = pd.DataFrame(rows)
        overdue = df[df.owed_sar > 0]
        route = overdue.segment.map({"struggling": "تحويل لمسبق الدفع مع استقطاع", "forgetful": "تذكير",
                                     "evader": "تقييد مبكر", "committed": "تذكير"}).value_counts().to_dict()
        top = df.sort_values(["score", "owed_sar"], ascending=False)
        demo = df[df.customer_id.isin(self.cast)]
        lst = pd.concat([demo, top[~top.customer_id.isin(self.cast)].head(34)]).sort_values(["score", "owed_sar"], ascending=False)
        return {"customers": len(df), "bill_shock": shock, "exceeding": int((ratio > 1.0001).sum()),
                "expected_overage_sar": round(extra, 0),
                "bill_method": "تقدير سريع لكل العملاء: معدل آخر 7 أيام × 30 يوم على باقة كل عميل",
                "segments": df.segment_ar.value_counts().to_dict(),
                "levels": df.level.value_counts().to_dict(),
                "overdue": {"customers": int(len(overdue)), "owed_sar": round(float(overdue.owed_sar.sum()), 0), "routes": route,
                            "kept_instead_of_suspended": int((overdue.segment != "evader").sum())},
                "risk_list": lst.to_dict("records"),
                "note": "سجل الدفع اصطناعي (4 سلوكيات بنسب مفترضة) ومؤشر الخطر بطاقة نقاط توضيحية؛ أسعار الباقات حقيقية."}

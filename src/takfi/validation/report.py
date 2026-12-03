"""Data-quality report for a generated run.

    uv run python -m takfi.validation.report               # data/generated/default
    uv run python -m takfi.validation.report --name summer
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from takfi.generator.changes import INCREASES
from takfi.generator.run import OBSERVED, OUTPUT_DIR
from takfi.validation.checks import run_all


def load_run(name: str = "default") -> dict[str, pd.DataFrame]:
    root = OUTPUT_DIR / name
    tables = {}
    for path in sorted((root / "observed").glob("*.parquet")):
        tables[path.stem] = pd.read_parquet(path)
    for path in sorted((root / "truth").glob("*.parquet")):
        tables[f"truth_{path.stem}"] = pd.read_parquet(path)
    if not tables:
        sys.exit(f"no run at {root}; generate it first")
    return tables


def increase_outcomes(t: dict) -> pd.DataFrame:
    """Cycles in which a planted increase was active, with the engine's outcome."""
    ch = t["truth_changes"][t["truth_changes"].scenario.isin(INCREASES)]
    cyc = t["truth_cycles"].merge(ch, on="customer_id", suffixes=("", "_change"))
    end = cyc.planned_end_at.fillna(cyc.renewal_date.max() + pd.Timedelta(days=1))
    active = (cyc.start_at < cyc.renewal_date) & (end > cyc.cycle_start)
    return cyc[active]


def _rank_lag1(x: pd.Series) -> float:
    return x.rank().autocorr(1)


def realized_noise(t: dict) -> list[str]:
    """Statistical validation: realized day-to-day CV and lag-1 autocorrelation of daily intent,
    for customers without planted changes, versus the configured CV and persistence (ar_phi).
    The lag-1 is measured the robust way: general intent, without zero / outlier days, minus the
    customer's own weekday mean (on log), rank correlation. Raw lag-1 is shown too: weekly swings,
    zero days and outliers pull it down, so it understates persistence."""
    quiet = t["truth_profiles"][~t["truth_profiles"].customer_id.isin(t["truth_changes"].customer_id)]
    quiet = quiet[quiet.scenario.isin(["stable", "high_stable", "missing_delayed", "addon_buyer"])]
    p = t["truth_periods"][t["truth_periods"].customer_id.isin(quiet.customer_id)]
    day = (p.groupby(["customer_id", "day_index"])
           .agg(g=("general_intent_mb", "sum"), s=("social_intent_mb", "sum"), start=("period_start", "min"),
                odd=("zero_day", "max"), outlier=("outlier_day", "max")).reset_index())
    day["mb"] = day.g + day.s
    stats = day.groupby("customer_id").mb.agg(realized_cv=lambda x: x.std() / x.mean(),
                                               lag1_raw=lambda x: x.autocorr(1)).reset_index()
    clean = day[~day.odd & ~day.outlier & (day.g > 0)].copy()
    clean["log"] = np.log(clean.g)
    clean["res"] = clean.log - clean.groupby(["customer_id", clean.start.dt.day_of_week]).log.transform("mean")
    stats = stats.merge(clean.groupby("customer_id").res.agg(lag1=_rank_lag1).reset_index(), on="customer_id")
    stats = stats.merge(quiet[["customer_id", "cv", "noise_family", "ar_phi"]], on="customer_id")
    lines = ["## التحقق الإحصائي (عملاء بدون تغيّر مزروع)", "",
             "التذبذب المحقق أعلى من المطلوب لأنه يشمل النمط الأسبوعي والمناسبات والأيام الشاذة.", "",
             "| CV المطلوب | عملاء | CV المحقق (الوسيط) |", "|---|---|---|"]
    for cv, g in stats.groupby("cv"):
        lines.append(f"| {cv} | {len(g)} | {g.realized_cv.median():.2f} |")
    lines += ["", "ارتباط اليوم بالذي قبله (معيار 14). «الصافي» بعد إزالة نمط أيام الأسبوع والأيام الصفرية والشاذة.", "",
              "| آلية التذبذب | الخام (الوسيط) | الصافي (الوسيط) |", "|---|---|---|"]
    for fam, g in stats.groupby("noise_family"):
        lines.append(f"| {fam} | {g.lag1_raw.median():.2f} | {g.lag1.median():.2f} |")
    ar = stats[stats.noise_family == "lognormal_ar1"]
    lines += ["", "AR(1): كل ما زاد الاستمرار المطلوب (ar_phi) زاد المحقق:", "", "| ar_phi | عملاء | الصافي (الوسيط) |", "|---|---|---|"]
    for band, g in ar.groupby(pd.cut(ar.ar_phi, [0, 0.3, 0.5, 0.7, 0.9]), observed=True):
        lines.append(f"| {band} | {len(g)} | {g.lag1.median():.2f} |")
    return lines + [""]


def _auc(pos: pd.Series, neg: pd.Series) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    r = pd.concat([pos, neg]).rank()
    return float((r.iloc[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pattern_overlap(t: dict) -> list[str]:
    """Criterion 34: how separable a planted increase is from natural variation, using a simple
    jump score on the TRUE daily demand (best case: no rationing, delay or loss): the largest
    ratio, within the cycle, of a 3-day mean to the 14 days before it. AUC 0.5 = no signal,
    1.0 = trivial. A useful benchmark sits in between."""
    p = t["truth_periods"]
    day = (p.groupby(["customer_id", "day_index"])
           .agg(mb=("general_intent_mb", "sum"), s=("social_intent_mb", "sum"), cycle_index=("cycle_index", "first"))
           .reset_index())
    day["mb"] += day.pop("s")
    g = day.groupby("customer_id").mb
    recent = g.transform(lambda x: x.rolling(3, min_periods=3).mean())
    before = g.transform(lambda x: x.shift(3).rolling(14, min_periods=7).mean())
    day["jump"] = recent / before.where(before > 0)
    cyc = day.groupby(["customer_id", "cycle_index"]).jump.max().rename("jump").reset_index().dropna()
    inc = increase_outcomes(t)[["customer_id", "cycle_index"]].drop_duplicates().assign(planted=True)
    cyc = cyc.merge(inc, on=["customer_id", "cycle_index"], how="left")
    cyc["planted"] = cyc.planted.eq(True)
    cyc = cyc.merge(t["truth_profiles"][["customer_id", "scenario"]], on="customer_id")
    pos = cyc[cyc.planted].jump
    lines = ["## تداخل الطبيعي مع غير الطبيعي (معيار 34)", "",
             "مؤشر قفزة بسيط على الطلب الحقيقي: أعلى نسبة لمتوسط 3 أيام إلى الـ14 يوم قبلها داخل الدورة. "
             "AUC = احتمال إن دورة فيها ارتفاع مزروع تاخذ مؤشر أعلى من دورة بدونه (0.5 = ما فيه فرق، 1 = فصل تام).", "",
             "| المقارنة | دورات بارتفاع | دورات أخرى | AUC |", "|---|---|---|---|"]
    groups = {"كل الدورات الأخرى": ~cyc.planted,
              "مستقر بدون تغيّر (stable, high_stable)": ~cyc.planted & cyc.scenario.isin(["stable", "high_stable"]),
              "تذبذب طبيعي يشبه التغيّر (seasonal, shared_event, weekly_peak, new_customer, zero_days)":
                  ~cyc.planted & cyc.scenario.isin(["seasonal", "shared_event", "weekly_peak", "new_customer", "zero_days"])}
    for label, mask in groups.items():
        if mask.any() and len(pos):
            lines.append(f"| {label} | {len(pos)} | {int(mask.sum())} | {_auc(pos, cyc[mask].jump):.2f} |")
    return lines + [""]


def summarize(t: dict, heavy_sample: int | None = None, rule_overrides: dict | None = None) -> list[str]:
    cyc = t["truth_cycles"]
    prof = t["truth_profiles"]
    u = t["usage_records"]
    lines = ["# تقرير جودة البيانات المولّدة", ""]
    lines += [f"- العملاء: {len(t['customers'])}، الدورات: {len(cyc)}، سجلات الـ6 ساعات: {len(u)}",
              f"- الشركات: {t['customers'].operator.value_counts().to_dict()}",
              f"- الباقات المختلفة: {t['subscriptions'].plan_id.nunique()}، "
              f"مواعيد بداية مختلفة: {t['subscriptions'].start_date.nunique()}",
              f"- **دورات فيها عجز: {cyc.had_deficit.mean():.0%}** ({cyc.had_deficit.sum()} من {len(cyc)})",
              f"- عملاء عندهم عجز في دورة واحدة على الأقل: {cyc.groupby('customer_id').had_deficit.any().mean():.0%}",
              f"- سجلات مفقودة: {u.is_missing.mean():.2%}، متأخرة أكثر من 6 ساعات: "
              f"{((u.record_available_at - u.period_end) > pd.Timedelta(hours=6)).mean():.2%}",
              f"- فترات استخدامها صفر وسجلها وصل: "
              f"{((u.general_used_mb == 0) & (u.social_used_mb == 0) & ~u.is_missing).sum()}",
              f"- إضافات مشتراة: {len(t['addon_purchases'])}، انتهت قبل التجديد: "
              f"{(t['addon_purchases'].merge(t['billing_cycles'], on=['customer_id', 'cycle_index']).pipe(lambda d: (d.expires_at < d.renewal_date).sum()))}",
              f"- توزيع CV: {prof.cv.value_counts().sort_index().to_dict()}",
              f"- آليات التذبذب: {prof.noise_family.value_counts().to_dict()}", ""]
    lines += realized_noise(t)
    lines += pattern_overlap(t)
    by = cyc.groupby("scenario").agg(customers=("customer_id", "nunique"), deficit_cycles=("had_deficit", "mean"))
    lines += ["## نسبة دورات العجز حسب السيناريو", "", "| السيناريو | عملاء | دورات فيها عجز |", "|---|---|---|"]
    lines += [f"| {s} | {int(r.customers)} | {r.deficit_cycles:.0%} |" for s, r in by.iterrows()]
    inc = increase_outcomes(t)
    lines += ["", "## دورات فيها ارتفاع مزروع",
              f"- كفتها الباقة: {(~inc.had_deficit).sum()}، صار فيها عجز: {inc.had_deficit.sum()}", ""]
    checks = run_all(t, heavy_sample, rule_overrides)
    note = f" (فحوصات إعادة الخصم على عينة {heavy_sample} عميل)" if heavy_sample else ""
    lines += [f"## فحوصات السلامة{note}", ""]
    lines += [f"- {'✅' if not v else '❌'} {name}" + (f": {v[:3]}" if v else "") for name, v in checks.items()]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    parser.add_argument("--sample", type=int, help="run the slow replay checks on N random customers")
    parser.add_argument("--all", action="store_true", help="run every check on every customer")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t = load_run(args.name)
    sample = None if args.all else (args.sample or (500 if len(t["customers"]) > 1000 else None))
    manifest = json.loads((OUTPUT_DIR / args.name / "manifest.json").read_text(encoding="utf-8"))
    rules = manifest.get("rule_overrides") or {}
    head = [f"> تجربة حساسية: قواعد مغيّرة {rules}", ""] if rules else []
    text = "\n".join(head + summarize(t, sample, rules))
    (OUTPUT_DIR / args.name / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

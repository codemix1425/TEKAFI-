"""Data-quality report for a generated run.

    uv run python -m takfi.validation.report               # data/generated/default
    uv run python -m takfi.validation.report --name summer
"""
import argparse
import sys
from pathlib import Path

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


def realized_noise(t: dict) -> list[str]:
    """Statistical validation: realized day-to-day CV and lag-1 autocorrelation of daily intent,
    for customers without planted changes, versus the configured CV."""
    quiet = t["truth_profiles"][~t["truth_profiles"].customer_id.isin(t["truth_changes"].customer_id)]
    quiet = quiet[quiet.scenario.isin(["stable", "high_stable", "missing_delayed", "addon_buyer"])]
    p = t["truth_periods"][t["truth_periods"].customer_id.isin(quiet.customer_id)]
    day = (p.groupby(["customer_id", "day_index"])[["general_intent_mb", "social_intent_mb"]].sum()
           .sum(axis=1).rename("mb").reset_index())
    stats = day.groupby("customer_id").mb.agg(
        realized_cv=lambda x: x.std() / x.mean(), lag1=lambda x: x.autocorr(1)).reset_index()
    stats = stats.merge(quiet[["customer_id", "cv", "noise_family"]], on="customer_id")
    lines = ["## التحقق الإحصائي (عملاء بدون تغيّر مزروع)", "",
             "التذبذب المحقق أعلى من المطلوب لأنه يشمل النمط الأسبوعي والمناسبات والأيام الشاذة.", "",
             "| CV المطلوب | عملاء | CV المحقق (الوسيط) |", "|---|---|---|"]
    for cv, g in stats.groupby("cv"):
        lines.append(f"| {cv} | {len(g)} | {g.realized_cv.median():.2f} |")
    lines += ["", "| آلية التذبذب | ارتباط اليوم بالذي قبله (الوسيط) |", "|---|---|"]
    for fam, g in stats.groupby("noise_family"):
        lines.append(f"| {fam} | {g.lag1.median():.2f} |")
    return lines + [""]


def summarize(t: dict, heavy_sample: int | None = None) -> list[str]:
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
    by = cyc.groupby("scenario").agg(customers=("customer_id", "nunique"), deficit_cycles=("had_deficit", "mean"))
    lines += ["## نسبة دورات العجز حسب السيناريو", "", "| السيناريو | عملاء | دورات فيها عجز |", "|---|---|---|"]
    lines += [f"| {s} | {int(r.customers)} | {r.deficit_cycles:.0%} |" for s, r in by.iterrows()]
    inc = increase_outcomes(t)
    lines += ["", "## دورات فيها ارتفاع مزروع",
              f"- كفتها الباقة: {(~inc.had_deficit).sum()}، صار فيها عجز: {inc.had_deficit.sum()}", ""]
    checks = run_all(t, heavy_sample)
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
    text = "\n".join(summarize(t, sample))
    (OUTPUT_DIR / args.name / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

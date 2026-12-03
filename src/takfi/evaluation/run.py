"""Score alerting methods on a generated run.

    uv run python -m takfi.evaluation.run                    # data/generated/default
    uv run python -m takfi.evaluation.run --name n10000

Features come from observed/ only; labels from truth/. Results are synthetic: they show how
methods compare on OUR simulated data, not real-world performance.
"""
import argparse
import sys
import time

import pandas as pd

from takfi.evaluation.labels import attach_labels
from takfi.evaluation.metrics import score
from takfi.features.snapshot import build_snapshots
from takfi.generator.run import OBSERVED, OUTPUT_DIR
from takfi.models.baselines import BASELINES
from takfi.validation.report import load_run

TARGETS = {"recall_24h": 0.70, "false_alert_rate": 0.20}


def evaluate(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = load_run(name)
    snaps = build_snapshots({k: t[k] for k in OBSERVED})
    snaps = attach_labels(snaps, t["truth_cycles"])
    snaps = snaps.merge(t["truth_profiles"][["customer_id", "scenario"]], on="customer_id")
    rows = []
    for method, fn in BASELINES.items():
        alert = fn(snaps)
        rows.append({"method": method, "group": "all", **score(snaps, alert)})
        for scenario, idx in snaps.groupby("scenario").groups.items():
            rows.append({"method": method, "group": scenario, **score(snaps.loc[idx], alert.loc[idx])})
    return pd.DataFrame(rows), snaps


def to_markdown(results: pd.DataFrame, name: str, n_snaps: int) -> str:
    main = results[results.group == "all"]
    lines = [f"# مقارنة الطرق المرجعية ({name})", "",
             f"لقطات تقييم: {n_snaps:,}. بيانات اصطناعية: النتائج للمقارنة بين الطرق وليست أداءً حقيقيًا.", "",
             "| الطريقة | تنبيهات | Precision | تنبيهات خاطئة | Recall قبل 24 ساعة | Recall قبل العجز | F1 (24h) | وسيط المهلة (ساعات) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in main.itertuples():
        lines.append(f"| {r.method} | {r.alerts} | {r.precision:.0%} | {r.false_alert_rate:.0%} | {r.recall_24h:.0%} "
                     f"| {r.recall_any:.0%} | {r.f1_24h:.2f} | {r.median_lead_hours:.0f} |")
    lines += ["", f"الأهداف: Recall قبل 24 ساعة ≥ {TARGETS['recall_24h']:.0%}، والتنبيهات الخاطئة ≤ {TARGETS['false_alert_rate']:.0%}.",
              "", "## حسب السيناريو", "", "| السيناريو | الطريقة | دورات عجز | تنبيهات خاطئة | Recall قبل 24 ساعة |", "|---|---|---|---|---|"]
    for r in results[results.group != "all"].sort_values(["group", "method"]).itertuples():
        lines.append(f"| {r.group} | {r.method} | {r.deficit_cycles} | {r.false_alert_rate:.0%} | {r.recall_24h:.0%} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    results, snaps = evaluate(args.name)
    text = to_markdown(results, args.name, len(snaps))
    (OUTPUT_DIR / args.name / "evaluation.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

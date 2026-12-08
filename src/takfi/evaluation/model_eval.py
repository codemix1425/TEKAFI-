"""Phase 5 evaluation: the model against the baselines, and the model's own quality.

    uv run python -m takfi.evaluation.model_eval --name n10000            # development: validation only
    uv run python -m takfi.evaluation.model_eval --name n10000 --final    # opens the frozen test set ONCE

Rules: every threshold is chosen on the validation customers; the test set is never used to choose
a model, a feature, a setting or a threshold. validation_late (validation customers in the test
period) is used only to measure the shift over time. Synthetic data: results compare methods on
OUR simulation, they are not real-world performance.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from takfi.evaluation.metrics import bootstrap, cycle_alerts, pick_threshold, pr_curve, score
from takfi.features.model_features import ALL_FEATURES
from takfi.generator.run import OUTPUT_DIR
from takfi.models.baselines import SCORES, usage_share_score
from takfi.models.dataset import frozen_test_rows, load_table, load_test_table, rows
from takfi.models.explain import ARABIC, global_importance, load_classifier
from takfi.generator.config import ROOT
from takfi.models.train import KINDS, PROB_GRID, load_settings, predict

FOCUS = ["temporary_spike", "persistent_increase", "gradual_increase", "seasonal", "social_fallback", "new_customer"]


def _risks(df: pd.DataFrame) -> dict[str, tuple[pd.Series, np.ndarray]]:
    return {"model": (df.p_cal, PROB_GRID),
            "moving_average_3d": (df.proj_3d.astype(float).fillna(0), SCORES["moving_average_3d"][1]),
            "alert_80": (usage_share_score(df), SCORES["alert_80"][1])}


def matched(sel: pd.DataFrame, ev: pd.DataFrame, settings: dict, fixed: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Thresholds from `sel` (validation), metrics on `ev`. Returns rows + chosen thresholds.
    `fixed` (the frozen thresholds) is used as is: nothing is re-selected in the final run."""
    out, chosen = [], {}
    r_sel, r_ev = _risks(sel), _risks(ev)
    conds = [("recall_24h", x) for x in settings["match_recall_24h"]] + \
            [("false_alert_rate", x) for x in settings["match_false_alert_rate"]]
    for method, (risk, grid) in r_sel.items():
        curve = None if fixed is not None else pr_curve(sel, risk, grid)
        for kind, target in conds:
            th = fixed[(method, kind, target)] if fixed is not None else pick_threshold(curve, **{kind: target})
            chosen[(method, kind, target)] = th
            row = {"method": method, "match": kind, "target": target, "threshold": th}
            if th is not None:
                alert = r_ev[method][0] >= th
                row |= score(ev, alert) | {f"ci_{k}": v for k, v in bootstrap(ev, alert).items()}
            out.append(row)
    return pd.DataFrame(out), chosen


def _ci(r, k) -> str:
    lo, hi = getattr(r, f"ci_{k}")
    return f"{getattr(r, k):.0%} ({lo:.0%}–{hi:.0%})"


def segments(ev: pd.DataFrame, chosen: dict) -> pd.DataFrame:
    """Per segment, each method at its own 'false alerts <= 20%' threshold (from validation)."""
    seg = {f"scenario: {s}": ev.scenario == s for s in sorted(ev.scenario.unique())}
    seg["high volatility (CV >= 0.6)"] = ev.cv >= 0.6
    seg["low volatility (CV <= 0.3)"] = ev.cv <= 0.3
    seg["cold start (tenure < 60 days at start)"] = ev.tenure_at_start < 60
    rows_ = []
    for method, (risk, _) in _risks(ev).items():
        th = chosen[(method, "false_alert_rate", 0.2)]
        if th is None:
            continue
        alert = risk >= th
        for name, mask in seg.items():
            if mask.any():
                rows_.append({"segment": name, "method": method, **score(ev[mask], alert[mask])})
    return pd.DataFrame(rows_)


def lead_vs_baseline(ev: pd.DataFrame, chosen: dict, target: float) -> dict:
    """Paired lead time on cycles both methods caught, each at its matched false-alert threshold."""
    r = _risks(ev)
    leads = {}
    for m in ("model", "moving_average_3d"):
        th = chosen[(m, "false_alert_rate", target)]
        if th is None:
            return {}
        c = cycle_alerts(ev, r[m][0] >= th).set_index(["customer_id", "cycle_index"])
        leads[m] = c.lead_hours.where(c.event_at.notna() & c.first_alert_at.notna())
    both = leads["model"].notna() & leads["moving_average_3d"].notna()
    d = (leads["model"] - leads["moving_average_3d"])[both]
    return {"cycles_both": int(both.sum()), "median_lead_model": float(leads["model"][both].median()),
            "median_lead_ma": float(leads["moving_average_3d"][both].median()), "median_diff": float(d.median()),
            "model_earlier": float((d > 0).mean()), "same": float((d == 0).mean()), "ma_earlier": float((d < 0).mean())}


def calibration(ev: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    y = ev.event_ahead.astype(int)
    base = np.full(len(ev), y.mean())
    stats = {"brier_raw": brier_score_loss(y, ev.p_raw), "brier_calibrated": brier_score_loss(y, ev.p_cal),
             "brier_base_rate": brier_score_loss(y, base), "average_precision": average_precision_score(y, ev.p_cal)}
    bins = pd.cut(ev.p_cal, np.linspace(0, 1, 11), include_lowest=True)
    rel = ev.groupby(bins, observed=True).agg(n=("p_cal", "size"), predicted=("p_cal", "mean"), observed=("event_ahead", "mean"))
    stats["ece"] = float((rel.n * (rel.predicted - rel.observed).abs()).sum() / rel.n.sum())
    return stats, rel.reset_index()


def _pinball(y: np.ndarray, q: np.ndarray, a: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def regression(ev: pd.DataFrame) -> pd.DataFrame:
    """Next-6-hour quantiles. 'observed' only where the record arrived and was uncensored (the
    training rule); 'true demand' on every period (simulation only), split by censoring."""
    out = []
    for kind in KINDS:
        raw = ev[[f"{kind}_p10_raw", f"{kind}_p50_raw", f"{kind}_p90_raw"]].to_numpy()
        crossing = float(((raw[:, 0] > raw[:, 1]) | (raw[:, 1] > raw[:, 2])).mean())
        ok = ev[f"{kind}_next_ok"]
        arrived = ev[f"{kind}_next_mb"].notna()
        for window, mask, col in (("uncensored", ok, f"{kind}_next_mb"), ("uncensored", ok, f"{kind}_true_next_mb"),
                                  ("censored", arrived & ~ok, f"{kind}_true_next_mb"),
                                  ("missing record", ~arrived, f"{kind}_true_next_mb")):
            d = ev[mask]
            y = d[col].to_numpy()
            row = {"kind": kind, "window": window, "against": "observed" if col.endswith("next_mb") and "true" not in col else "true demand (simulation only)",
                   "rows": len(d), "crossing_raw": crossing}
            for a, name in ((0.1, "p10"), (0.5, "p50"), (0.9, "p90")):
                row[f"pinball_{name}"] = _pinball(y, d[f"{kind}_{name}"].to_numpy(), a)
            row["coverage_80"] = float(((y >= d[f"{kind}_p10"]) & (y <= d[f"{kind}_p90"])).mean())
            row["below_p10"] = float((y < d[f"{kind}_p10"]).mean())
            row["above_p90"] = float((y > d[f"{kind}_p90"]).mean())
            row["mean_y"] = float(y.mean())
            row["mae_p50"] = float(np.abs(y - d[f"{kind}_p50"]).mean())
            out.append(row)
    return pd.DataFrame(out)


def selection_bias(table: pd.DataFrame) -> pd.DataFrame:
    """What the next-6-hour training rule leaves out, measured on TRUE demand (simulation only)."""
    out = []
    for role in ("train", "validation"):
        df = table[table.role == role]
        for kind in KINDS:
            y = df[f"{kind}_true_next_mb"]
            ok = df[f"{kind}_next_ok"]
            missing = df[f"{kind}_next_mb"].isna()
            out.append({"role": role, "kind": kind, "periods": len(df), "kept": float(ok.mean()),
                        "excluded_censored": float((~ok & ~missing).mean()), "excluded_missing": float(missing.mean()),
                        "mean_all": float(y.mean()), "mean_kept": float(y[ok].mean()),
                        "mean_censored": float(y[~ok & ~missing].mean()),
                        "p90_all": float(y.quantile(0.9)), "p90_kept": float(y[ok].quantile(0.9))})
    return pd.DataFrame(out)


def shift(parts: dict[str, pd.DataFrame], chosen: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = []
    for role, df in parts.items():
        c = df.groupby(["customer_id", "cycle_index"]).event_at.first()
        row = {"role": role, "cycles": len(c), "event_rate": float(c.notna().mean()),
               "in_event_share": float(df.in_event_now.mean()),
               "brier": brier_score_loss(df.event_ahead.astype(int), df.p_cal),
               "average_precision": average_precision_score(df.event_ahead.astype(int), df.p_cal)}
        for m, (risk, _) in _risks(df).items():
            th = chosen[(m, "false_alert_rate", 0.2)]
            if th is not None and m != "alert_80":
                s = score(df, risk >= th)
                row[f"{m}_far"], row[f"{m}_recall_24h"] = s["false_alert_rate"], s["recall_24h"]
        out.append(row)
    a, b = parts["validation"], parts["validation_late"]
    smd = {}
    for f in ALL_FEATURES:
        x, y = a[f].astype(float), b[f].astype(float)
        sd = np.sqrt((x.var() + y.var()) / 2)
        smd[f] = (y.mean() - x.mean()) / sd if sd > 0 else 0.0
    drift = pd.Series(smd).abs().sort_values(ascending=False).head(10)
    drift = pd.DataFrame({"feature": drift.index, "abs_smd": drift.to_numpy(),
                          "direction": [np.sign(smd[f]) for f in drift.index]})
    return pd.DataFrame(out), drift


def overfitting(table: pd.DataFrame) -> pd.DataFrame:
    """Same metrics on train / validation / calibration rows: a big train-validation gap = overfitting."""
    out = []
    for role in ("train", "validation", "calibration"):
        df = rows(table, role)
        y = df.event_ahead.astype(int)
        row = {"role": role, "rows": len(df), "brier_raw": brier_score_loss(y, df.p_raw),
               "average_precision": average_precision_score(y, df.p_raw)}
        g = df[df.general_next_ok]
        row["pinball_p50_general"] = _pinball(g.general_next_mb.to_numpy(), g.general_p50.to_numpy(), 0.5)
        row["coverage_general"] = float(((g.general_next_mb >= g.general_p10) & (g.general_next_mb <= g.general_p90)).mean())
        out.append(row)
    return pd.DataFrame(out)


def threshold_transfer(val: pd.DataFrame, cal: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Selection bias of choosing thresholds on validation and reading results on the same rows:
    the same thresholds on the calibration customers (same period, never used for thresholds)."""
    a, _ = matched(val, val, settings)
    b, _ = matched(val, cal, settings)
    keys = ["method", "match", "target"]
    m = a[keys + ["threshold", "false_alert_rate", "recall_24h"]].merge(
        b[keys + ["false_alert_rate", "recall_24h"]], on=keys, suffixes=("_val", "_cal"))
    return m[m.threshold.notna()]


FROZEN_CODE = [
    "src/takfi/catalog.py", "src/takfi/engine/allowance.py", "src/takfi/features/snapshot.py",
    "src/takfi/features/model_features.py", "src/takfi/evaluation/labels.py", "src/takfi/evaluation/splits.py",
    "src/takfi/evaluation/metrics.py", "src/takfi/evaluation/model_eval.py", "src/takfi/evaluation/forecast_eval.py",
    "src/takfi/models/dataset.py", "src/takfi/models/train.py", "src/takfi/models/baselines.py",
    "src/takfi/models/explain.py", "src/takfi/decision/montecarlo.py", "src/takfi/decision/optimizer.py",
    "configs/model.yaml", "configs/generator.yaml", "configs/scenarios.yaml",
]
PRIMARY = ("model", "false_alert_rate", 0.10)  # approved: false alerts <= 10%


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hashes(name: str) -> dict:
    """Everything the final result depends on, except the test rows themselves."""
    run = OUTPUT_DIR / name
    model_dir = run / "model"
    files = {f"model/{p.name}": p for p in sorted(model_dir.iterdir())
             if p.is_file() and (p.name.startswith(("classifier", "calibration", "quantile_"))
             or p.name in ("predictions_dev.parquet", "forecast_selection.json"))}
    files |= {f"run/{n}": run / n for n in ("manifest.json", "split_manifest.csv", "split_manifest.json", "model_table_dev.parquet")}
    files |= {c: ROOT / c for c in FROZEN_CODE}
    files |= {f"catalog/{p.parent.name}/{p.name}": p for p in sorted((ROOT / "data" / "catalog").glob("*/*"))}
    return {k: _sha(v) for k, v in files.items()}


def _dev(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Development table (no test rows) with the development predictions, and its validation rows."""
    table = load_table(name)
    preds = pd.read_parquet(OUTPUT_DIR / name / "model" / "predictions_dev.parquet")
    table = table.merge(preds, on=["customer_id", "t"], how="left", validate="one_to_one")
    return table, rows(table, "validation")


def _environment() -> dict:
    import platform
    import subprocess
    import lightgbm
    import sklearn
    env = {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
           "numpy": np.__version__, "pandas": pd.__version__}
    try:
        env["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        env["git_dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    except OSError:
        env["git_commit"], env["git_dirty"] = None, None
    return env


def _test_sha(name: str) -> str:
    """The test file hash fixed when the table was built (its bytes, never its content)."""
    m = OUTPUT_DIR / name / "test_manifest.json"
    if not m.is_file():
        raise SystemExit(f"{m} missing: rebuild the table with takfi.models.dataset")
    return json.loads(m.read_text())["sha256"]


def freeze(name: str) -> dict:
    """Write model/frozen.json: hashes of models, code, configs, catalog, split and development
    predictions, the test file hash, the environment, plus every threshold, all decided on validation."""
    from takfi.features.model_features import GROUPS
    settings = load_settings()
    _, val = _dev(name)
    _, chosen = matched(val, val, settings)
    frozen = {"run": name, "frozen_at": datetime.now(timezone.utc).isoformat(), "hashes": _hashes(name),
              "test_sha256": _test_sha(name), "environment": _environment(),
              "features": GROUPS, "settings": settings,
              "thresholds": [{"method": m, "match": k, "target": x, "threshold": th} for (m, k, x), th in chosen.items()],
              "primary_alert": {"method": PRIMARY[0], "match": PRIMARY[1], "target": PRIMARY[2], "threshold": chosen[PRIMARY]}}
    (OUTPUT_DIR / name / "model" / "frozen.json").write_text(json.dumps(frozen, indent=2, default=str))
    return frozen


REQUIRED = ("model/predictions_dev.parquet", "run/split_manifest.csv", "run/split_manifest.json",
            "run/model_table_dev.parquet", "run/manifest.json")


def frozen_thresholds(frozen: dict) -> dict:
    return {(r["method"], r["match"], r["target"]): r["threshold"] for r in frozen["thresholds"]}


def check_frozen(name: str) -> dict:
    """Refuse to open the test set unless nothing changed since freezing, the test file is the
    one fixed at build time, and the final evaluation has not been run before."""
    model_dir = OUTPUT_DIR / name / "model"
    path = model_dir / "frozen.json"
    if not path.exists():
        raise SystemExit(f"freeze first: uv run python -m takfi.evaluation.model_eval --name {name} --freeze")
    if (model_dir / "final_lock.json").exists():
        raise SystemExit("the final evaluation was already run (model/final_lock.json): the test set opens once")
    frozen = json.loads(path.read_text())
    if "test_sha256" not in frozen or frozen.get("run") != name:
        raise SystemExit("frozen.json has no test hash or names another run: freeze again")
    if _test_sha(name) != frozen["test_sha256"]:
        raise SystemExit("test_manifest.json changed after freezing")
    if not any(k.startswith("model/classifier") for k in frozen["hashes"]):
        raise SystemExit("frozen.json lists no classifier")
    missing = [k for k in REQUIRED if k not in frozen["hashes"]]
    if missing:
        raise SystemExit(f"required files missing when frozen: {missing}")
    now = _hashes(name)
    changed = sorted(k for k in set(now) | set(frozen["hashes"]) if now.get(k) != frozen["hashes"].get(k))
    if changed:
        raise SystemExit(f"changed after freezing: {changed}")
    if frozen["settings"] != load_settings():
        raise SystemExit("configs/model.yaml changed after freezing")
    _, val = _dev(name)
    _, chosen = matched(val, val, load_settings())
    for r in frozen["thresholds"]:
        if chosen[(r["method"], r["match"], r["target"])] != r["threshold"]:
            raise SystemExit(f"threshold changed after freezing: {r}")
    return frozen


def report(name: str, final: bool) -> str:
    settings = load_settings()
    frozen = check_frozen(name) if final else None  # before any test row is read
    table, val = _dev(name)
    exp = json.loads((OUTPUT_DIR / name / "model" / "experiment.json").read_text())
    if final:  # lock first: even a crash after this point counts as having opened the test set
        (OUTPUT_DIR / name / "model" / "final_lock.json").write_text(json.dumps(
            {"run": name, "opened_at": datetime.now(timezone.utc).isoformat(),
             "frozen_sha256": _sha(OUTPUT_DIR / name / "model" / "frozen.json")}, indent=2))
        test = load_test_table(name, frozen)
        test = test.merge(predict(test, OUTPUT_DIR / name / "model"), on=["customer_id", "t"], how="left", validate="one_to_one")
        ev = frozen_test_rows(test)
    else:
        ev = val
    where = "Test (مجمّد، يُفتح مرة واحدة)" if final else "Validation (تطوير؛ العتبة مختارة على نفس البيانات، فالنتيجة متفائلة)"
    asp = settings["aspirational"]

    m, chosen = matched(val, ev, settings, frozen_thresholds(frozen) if final else None)
    L = [f"# تقييم النموذج ({name}) — {'نهائي' if final else 'تطوير'}", "",
         f"البيانات المقيَّمة: **{where}**، {ev.groupby(['customer_id', 'cycle_index']).ngroups:,} دورة. "
         "الهدف: نفاد الإنترنت العام قبل التجديد. بيانات اصطناعية.", "",
         "## 1. المقارنة عند نفس المستوى", "",
         "العتبة لكل طريقة مختارة على Validation. بين القوسين فترة ثقة 95% (bootstrap على العملاء).", "",
         "| الطريقة | الشرط | العتبة | تنبيهات خاطئة | Recall قبل 24 ساعة | Precision | F1 (24h) | وسيط المهلة (ساعة) |", "|---|---|---|---|---|---|---|---|"]
    for r in m.sort_values(["match", "target", "method"]).itertuples():
        cond = f"Recall ≥ {r.target:.0%}" if r.match == "recall_24h" else f"خاطئة ≤ {r.target:.0%}"
        if pd.isna(r.threshold):
            L.append(f"| {r.method} | {cond} | — | ما فيه عتبة تحقق الشرط على Validation | | | | |")
        else:
            L.append(f"| {r.method} | {cond} | {r.threshold:g} | {_ci(r, 'false_alert_rate')} | {_ci(r, 'recall_24h')} | "
                     f"{_ci(r, 'precision')} | {r.f1_24h:.2f} | {r.median_lead_hours:.0f} |")
    L += ["", f"الهدف الطموح (غير ملزم): Recall قبل 24 ساعة ≥ {asp['recall_24h']:.0%} مع تنبيهات خاطئة ≤ {asp['false_alert_rate']:.0%}.", ""]

    L += ["## 2. المهلة مقارنة بالمتوسط المتحرك (نفس الدورات، كل طريقة عند عتبتها)", "",
          "| الشرط | دورات مسكها الاثنين | وسيط مهلة النموذج | وسيط مهلة المتوسط | وسيط الفرق | النموذج أبكر | متساوي | المتوسط أبكر |", "|---|---|---|---|---|---|---|---|"]
    for target in settings["match_false_alert_rate"]:
        d = lead_vs_baseline(ev, chosen, target)
        if d:
            L.append(f"| خاطئة ≤ {target:.0%} | {d['cycles_both']} | {d['median_lead_model']:.0f} | {d['median_lead_ma']:.0f} | "
                     f"{d['median_diff']:+.0f} | {d['model_earlier']:.0%} | {d['same']:.0%} | {d['ma_earlier']:.0%} |")
        else:
            L.append(f"| خاطئة ≤ {target:.0%} | ما فيه عتبة لإحدى الطريقتين | | | | | | |")
    L.append("")

    seg = segments(ev, chosen)
    L += ["## 3. حسب السيناريو ونوع العميل (كل طريقة عند عتبة «خاطئة ≤ 20%»)", "",
          "| الشريحة | دورات نفاد | النموذج: خاطئة / Recall 24h | المتوسط المتحرك: خاطئة / Recall 24h | 80%: خاطئة / Recall 24h |", "|---|---|---|---|---|"]
    for s, g in seg.groupby("segment", sort=False):
        by = g.set_index("method")
        cell = lambda mm: (f"{by.at[mm, 'false_alert_rate']:.0%} / {by.at[mm, 'recall_24h']:.0%}" if mm in by.index else "—")
        star = " ★" if any(f in s for f in FOCUS) or "volatility" in s or "cold" in s else ""
        L.append(f"| {s}{star} | {int(by.event_cycles.iloc[0])} | {cell('model')} | {cell('moving_average_3d')} | {cell('alert_80')} |")
    L += ["", "★ الشرائح المطلوب التركيز عليها. الشرائح الصغيرة (أقل من 30 دورة نفاد) تذبذبها عالٍ.", ""]

    cal, rel = calibration(ev)
    L += ["## 4. المعايرة (لقطات قبل النفاد)", "",
          f"- Brier: الخام {cal['brier_raw']:.4f}، بعد Isotonic {cal['brier_calibrated']:.4f}، "
          f"ومرجع «النسبة العامة» {cal['brier_base_rate']:.4f}. ECE = {cal['ece']:.3f}. Average precision = {cal['average_precision']:.3f}.", "",
          "| الاحتمال المتوقع | لقطات | المتوسط المتوقع | النسبة الفعلية |", "|---|---|---|---|"]
    L += [f"| {r.p_cal} | {r.n:,} | {r.predicted:.2f} | {r.observed:.2f} |" for r in rel.itertuples()]
    L.append("")

    reg = regression(ev)
    L += ["## 5. توقع استهلاك الـ6 ساعات القادمة (P10 / P50 / P90، MB)", "",
          "مدرَّب على الفترات اللي وصل سجلها وما انقطع فيها الاستهلاك (رصيد باقٍ بعدها). "
          "«true demand» مقارنة بالطلب الحقيقي من المحاكاة فقط، بما فيها الفترات المراقَبة والمفقودة.", "",
          "| النوع | الفترات | مقارنة بـ | عددها | Pinball P10 | P50 | P90 | تغطية P10–P90 (الهدف 80%) | تحت P10 | فوق P90 | MAE P50 | متوسط الحقيقة |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in reg.itertuples():
        L.append(f"| {r.kind} | {r.window} | {r.against} | {r.rows:,} | {r.pinball_p10:.1f} | {r.pinball_p50:.1f} | {r.pinball_p90:.1f} | "
                 f"{r.coverage_80:.0%} | {r.below_p10:.0%} | {r.above_p90:.0%} | {r.mae_p50:.1f} | {r.mean_y:.1f} |")
    cross = reg.groupby("kind").crossing_raw.first()
    L += ["", "تقاطع الكمّيات قبل الإصلاح (P10 > P50 أو P50 > P90): " +
          "، ".join(f"{k} {v:.2%}" for k, v in cross.items()) + ". بعد الترتيب (sorting) = 0%.", ""]
    if not final:
        sb = selection_bias(table)
        L += ["**انحياز الاختيار المتبقي** (الطلب الحقيقي للفترة، محاكاة فقط):", "",
              "| المجموعة | النوع | فترات | محتفظ بها | مستبعدة (مراقَبة) | مستبعدة (سجل مفقود) | متوسط الكل | متوسط المحتفظ | متوسط المراقَبة | P90 الكل | P90 المحتفظ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r.role} | {r.kind} | {r.periods:,} | {r.kept:.1%} | {r.excluded_censored:.1%} | {r.excluded_missing:.1%} | "
              f"{r.mean_all:.0f} | {r.mean_kept:.0f} | {r.mean_censored:.0f} | {r.p90_all:.0f} | {r.p90_kept:.0f} |" for r in sb.itertuples()]
        L += ["", "يوم النفاد وحجم العجز وموثوقية التوصية: Monte Carlo في `forecast_eval.json`.", ""]

    parts = {"validation": val, "validation_late": table[(table.role == "validation_late") & ~table.already_event]}
    if final:
        parts["test"] = ev
    sh, drift = shift(parts, chosen)
    L += ["## 6. التحوّل الزمني (نفس عملاء Validation: قبل تاريخ الفصل وبعده" + ("، ثم Test" if final else "") + ")", "",
          "`validation_late` لا يُستخدم لاختيار أي شيء، فقط لقياس أثر الزمن مع ثبات العملاء.", "",
          "| المجموعة | دورات | نسبة النفاد | لقطات داخل مناسبة | Brier | AP | النموذج: خاطئة / Recall | المتوسط: خاطئة / Recall |", "|---|---|---|---|---|---|---|---|"]
    for r in sh.itertuples():
        L.append(f"| {r.role} | {r.cycles:,} | {r.event_rate:.0%} | {r.in_event_share:.0%} | {r.brier:.4f} | {r.average_precision:.3f} | "
                 f"{getattr(r, 'model_far', np.nan):.0%} / {getattr(r, 'model_recall_24h', np.nan):.0%} | "
                 f"{getattr(r, 'moving_average_3d_far', np.nan):.0%} / {getattr(r, 'moving_average_3d_recall_24h', np.nan):.0%} |")
    L += ["", "أكثر الميزات تغيّرًا بين الفترتين (فرق المتوسط المعياري، نفس العملاء):", "",
          "| الميزة | الفرق | الاتجاه |", "|---|---|---|"]
    L += [f"| {ARABIC[r.feature]} (`{r.feature}`) | {r.abs_smd:.2f} | {'↑' if r.direction > 0 else '↓'} |" for r in drift.itertuples()]
    L.append("")

    clf = load_classifier(OUTPUT_DIR / name / "model")
    imp = global_importance(clf, val.sample(min(20000, len(val)), random_state=0))
    L += ["## 7. أهم الأسباب حسب SHAP (Validation، متوسط القيمة المطلقة)", "", "| الميزة | الأثر |", "|---|---|"]
    L += [f"| {ARABIC[f]} (`{f}`) | {v:.3f} |" for f, v in imp.head(12).items()]
    L.append("")

    ab = exp.get("ablation_validation")
    if ab:
        L += ["## 8. Ablation (Validation، عينة تدريب أصغر لكل التجارب بالتساوي)", "",
              "| بدون | ميزات | AP | Recall 24h عند خاطئة ≤ 20% | خاطئة عند Recall ≥ 90% |", "|---|---|---|---|---|"]
        for k, v in ab.items():
            L.append(f"| {'لا شيء (كامل)' if k == 'none' else k} | {v['features']} | {v['average_precision']:.3f} | "
                     f"{v['recall_24h_at_far20']:.0%} | {v['far_at_recall90']:.0%} |")
        L.append("")
    if not final:
        ov = overfitting(table)
        L += ["## 9. فحص الـOverfitting (نفس المقاييس على Train وValidation وCalibration)", "",
              "| المجموعة | لقطات | Brier (خام) | AP (خام) | Pinball P50 عام (غير مراقَب) | تغطية P10–P90 عام |", "|---|---|---|---|---|---|"]
        L += [f"| {r.role} | {r.rows:,} | {r.brier_raw:.4f} | {r.average_precision:.3f} | {r.pinball_p50_general:.1f} | {r.coverage_general:.0%} |"
              for r in ov.itertuples()]
        tt = threshold_transfer(val, rows(table, "calibration"), settings)
        L += ["", "## 10. انحياز اختيار العتبة", "",
              "العتبة مختارة على Validation. نقيسها على Validation نفسها (متفائل) وعلى عملاء Calibration (ما اختيرت عليهم).", "",
              "| الطريقة | الشرط | العتبة | خاطئة: Validation → Calibration | Recall 24h: Validation → Calibration |", "|---|---|---|---|---|"]
        for r in tt.sort_values(["match", "target", "method"]).itertuples():
            cond = f"Recall ≥ {r.target:.0%}" if r.match == "recall_24h" else f"خاطئة ≤ {r.target:.0%}"
            L.append(f"| {r.method} | {cond} | {r.threshold:g} | {r.false_alert_rate_val:.0%} → {r.false_alert_rate_cal:.0%} | "
                     f"{r.recall_24h_val:.0%} → {r.recall_24h_cal:.0%} |")
        L.append("")
    L += ["## ملاحظات", "", f"- التدريب: {exp['rows']['train']:,} لقطة، شجرات المصنّف {exp['classifier']['best_iteration']}. "
          f"الإعدادات في `configs/model.yaml` و`experiments/{name}.json`."]
    seg.to_csv(OUTPUT_DIR / name / "model" / f"segments_{'final' if final else 'dev'}.csv", index=False)
    return "\n".join(L)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="default")
    parser.add_argument("--final", action="store_true", help="evaluate on the frozen test set")
    parser.add_argument("--freeze", action="store_true", help="record model, features, settings, thresholds")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.freeze:
        f = freeze(args.name)
        print(json.dumps({"hashed_files": len(f["hashes"]), "primary_alert": f["primary_alert"]}, indent=2))
        return
    text = report(args.name, args.final)
    (OUTPUT_DIR / args.name / "model" / f"evaluation_{'final' if args.final else 'dev'}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

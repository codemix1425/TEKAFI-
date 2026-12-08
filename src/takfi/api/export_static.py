"""Static copy of the customer and operator pages for a simple website (no Python server).

    uv run python -m takfi.api.export_static                    # -> site/ (open site/index.html via any web host)
    uv run python -m takfi.api.export_static --ids C00119,C00145 --step-hours 24 --out site

Every JSON file is the API's own answer (takfi.api.service), written in advance for a few chosen
demo customers at one time per day of their current cycle. The page reads them instead of calling
the API (web_static/config.js -> TAKFI_STATIC = true). What-if: a grid of usage changes (-50%..+100%,
step 10) and each add-on alone. Upload the whole folder: index.html, static/, data/.
"""
import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from takfi.generator.config import ROOT
from takfi.generator.run import OUTPUT_DIR

# demo cast: one scenario each (the scenario itself is never shown on the page)
CAST = [("temporary_spike", "فهد", True), ("persistent_increase", "نورة", True), ("social_fallback", "سلمان", True),
        ("gradual_increase", "ريم", True), ("stable", "عبدالله", False), ("weekly_peak", "سارة", False)]
_S = None


def _init(name: str) -> None:
    global _S
    from takfi.api.service import Store
    _S = Store(name)


def _key(t: pd.Timestamp) -> str:
    return t.isoformat().replace(":", "-")


def choose(name: str) -> list[tuple[str, str]]:
    """For each cast scenario: a test customer whose 3rd cycle has >= 7 days behind and >= 2 days
    ahead of the demo clock; risky ones run out AFTER the clock (the page shows it coming)."""
    from takfi.api.service import Store
    s = Store(name)
    p1 = OUTPUT_DIR / name / "p1"
    truth = pd.read_parquet(p1 / "model_table_test.parquet", columns=["customer_id", "scenario", "event_at"]).drop_duplicates("customer_id")
    c3 = s.cycles[s.cycles.cycle_index == 3].set_index("customer_id")
    out = []
    for scen, persona, risky in CAST:
        for r in truth[truth.scenario == scen].sort_values("customer_id").itertuples():
            c = c3.loc[r.customer_id]
            if not (c.cycle_start + pd.Timedelta(days=7) <= s.clock <= c.renewal_date - pd.Timedelta(days=2)):
                continue
            ok = (pd.notna(r.event_at) and r.event_at > s.clock + pd.Timedelta(hours=12)) if risky else pd.isna(r.event_at)
            if ok and s.plans(r.customer_id).get("available"):
                out.append((r.customer_id, persona))
                break
    return out


def export_customer(args: tuple[str, int]) -> tuple[str, dict]:
    cid, step = args
    s, files = _S, {}
    default = s.at_for(cid, None)
    snaps = s.snaps.loc[cid].index
    times = [t for t in snaps if ((t - default) / pd.Timedelta(hours=step)) % 1 == 0]
    files["meta.json"] = {"times": [t.isoformat() for t in times], "default": default.isoformat()}
    files["addons.json"] = [{"id": a.addon_id, "name": a.name, "general_gb": a.general_gb, "social_gb": a.social_gb,
                             "validity_days": a.validity_days, "price_sar": a.price_halala / 100}
                            for a in sorted(s.cats[s.operator[cid]].addons.values(), key=lambda a: a.price_halala)]
    files["risk-timeline.json"] = s.risk_timeline(cid)
    files["status.json"] = s.status(cid)
    addon_ids = [a["id"] for a in files["addons.json"]]
    for t in times:
        at, k = t.isoformat(), _key(t)
        for ep in ("status", "forecast", "explain", "history", "dna", "recommendations", "plans"):
            files[f"{k}/{ep}.json"] = getattr(s, ep)(cid, at)
        grid = {}
        for v in range(-50, 101, 10):
            grid[f"|{v}"] = s.whatif(cid, at, (), max(v, 0) / 100, max(-v, 0) / 100)
        for a in addon_ids:
            grid[f"{a}|0"] = s.whatif(cid, at, (a,), 0.0, 0.0)
        files[f"{k}/whatif.json"] = grid
    return cid, files


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, default=str, separators=(",", ":")), encoding="utf-8")


def export_postpaid(s, out: Path) -> None:
    """The postpaid section: one JSON per demo customer + the list + the operator page."""
    from takfi.postpaid.service import PostpaidStore
    p = PostpaidStore(s)
    _write(out / "data" / "postpaid" / "customers.json", p.customers())
    for cid in p.cast:
        _write(out / "data" / "postpaid" / "c" / f"{cid}.json", p.customer(cid))
    _write(out / "data" / "postpaid" / "operator.json", p.operator())
    print("postpaid:", len(p.cast), "customers", flush=True)


def copy_assets(out: Path) -> None:
    """Page, script, styles and fonts only (no data): also used alone with --assets-only."""
    from takfi.api import fonts
    web = ROOT / "web_static"
    (out / "static").mkdir(parents=True, exist_ok=True)
    v = str(int(time.time()))  # cache-busting: phones keep old scripts otherwise
    html = (web / "index.html").read_text(encoding="utf-8")
    for f in ("fonts.css", "app.css", "config.js", "app.js", "postpaid.js", "bot.js"):
        html = html.replace(f'static/{f}"', f'static/{f}?v={v}"')
    (out / "index.html").write_text(html, encoding="utf-8")
    for f in ("app.js", "postpaid.js", "bot.js", "app.css", "logo.svg", "icon.svg"):
        shutil.copyfile(web / f, out / "static" / f)
    (out / "static" / "fonts.css").write_text(fonts.css(), encoding="utf-8")
    if (out / "static" / "fonts").exists():
        shutil.rmtree(out / "static" / "fonts")
    if (web / "fonts").exists():
        shutil.copytree(web / "fonts", out / "static" / "fonts")
    (out / "static" / "config.js").write_text("window.TAKFI_STATIC = true;\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="n10000")
    parser.add_argument("--ids", default="", help="comma-separated customer ids (default: the demo cast)")
    parser.add_argument("--step-hours", type=int, default=24)
    parser.add_argument("--out", default=str(ROOT / "site"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--assets-only", action="store_true", help="update page/script/styles/fonts, keep data/")
    parser.add_argument("--postpaid-only", action="store_true", help="(re)write data/postpaid/ only, keep the rest")
    a = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.assets_only or a.postpaid_only:
        copy_assets(Path(a.out))
        if a.postpaid_only:
            from takfi.api.service import Store
            export_postpaid(Store(a.name), Path(a.out))
        print("assets updated:", a.out)
        return
    t0 = time.time()
    cast = [(c, "") for c in a.ids.split(",") if c] or choose(a.name)
    print("customers:", cast, flush=True)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    copy_assets(out)

    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.name,)) as ex:
        for cid, files in ex.map(export_customer, [(c, a.step_hours) for c, _ in cast]):
            for rel, obj in files.items():
                _write(out / "data" / "c" / cid / rel, obj)
            print(cid, len(files), "files", round(time.time() - t0), "s", flush=True)

    from takfi.api.service import Store
    from takfi.business.impact import compute
    s = Store(a.name)
    ids = {c for c, _ in cast}
    persona = dict(cast)
    custs = [dict(r, persona=persona[r["customer_id"]]) for r in s.customers(None, 2000) if r["customer_id"] in ids]
    _write(out / "data" / "customers.json", custs)
    _write(out / "data" / "health.json", {"ok": True, "run": a.name, "customers": len(s.ids), "demo_customers": len(custs),
                                          "demo_clock": s.clock.isoformat(), "model": s.version, "static": True})
    _write(out / "data" / "alert-presets.json", s.alert_presets())
    _write(out / "data" / "operator" / "overview.json", s.overview())
    _write(out / "data" / "operator" / "risk-list.json", custs)
    _write(out / "data" / "operator" / "performance.json", s.performance())
    for sc in ("conservative", "medium", "optimistic"):
        _write(out / "data" / "business" / f"impact-{sc}.json", compute(sc))
    export_postpaid(s, out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"done: {out} ({size / 2**20:.1f} MB) in {round(time.time() - t0)} s")


if __name__ == "__main__":
    main()

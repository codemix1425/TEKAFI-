"""Load configs/generator.yaml + configs/scenarios.yaml and check them against the catalog."""
from datetime import date, datetime
from pathlib import Path

import yaml

from takfi import catalog

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"


def _as_datetime(value) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    return datetime.fromisoformat(str(value))


def load_config(generator_path: Path | None = None, scenarios_path: Path | None = None, **overrides) -> dict:
    cfg = yaml.safe_load((generator_path or CONFIG_DIR / "generator.yaml").read_text(encoding="utf-8"))
    cfg["scenarios"] = yaml.safe_load((scenarios_path or CONFIG_DIR / "scenarios.yaml").read_text(encoding="utf-8"))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["start_date"] = _as_datetime(cfg["start_date"])
    for event in cfg["calendar_events"]:
        event["start"], event["end"] = _as_datetime(event["start"]), _as_datetime(event["end"])
    for event in cfg["shared_events"]:
        event["date"] = _as_datetime(event["date"])
    _validate(cfg)
    return cfg


def _validate(cfg: dict) -> None:
    cats = catalog.load_all()
    for op, pool in cfg["plan_pool"].items():
        for plan_id in pool:
            plan = cats[op].plans.get(plan_id)
            if plan is None:
                raise ValueError(f"plan_pool: unknown {op} plan {plan_id}")
            if plan.cycle_days > 30:
                raise ValueError(f"plan_pool: {plan_id} has a {plan.cycle_days}-day cycle (max 30)")
    if abs(sum(cfg["operator_share"].values()) - 1) > 1e-9:
        raise ValueError("operator_share must sum to 1")
    for op in cfg["operator_share"]:
        if not any(cats[op].plans[p].social_gb for p in cfg["plan_pool"][op]):
            raise ValueError(f"plan_pool[{op}] needs a plan with a finite social quota")

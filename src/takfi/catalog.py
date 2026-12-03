"""Load and validate the catalog (MB and halalas, integers).

Each operator has its own folder: plans.csv, addons.csv, rules.yaml. Offers are never
mixed across operators.
"""
import csv
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

MB_PER_GB = 1024
UNLIMITED_MB = 10**12  # sentinel balance of an unlimited allowance
CATALOG_DIR = Path(__file__).resolve().parents[2] / "data" / "catalog"
Operator = Literal["stc", "mobily", "zain"]


def _to_mb(gb: int | None) -> int:
    return UNLIMITED_MB if gb is None else gb * MB_PER_GB


class _Offer(BaseModel):
    model_config = ConfigDict(frozen=True)

    operator: Operator = "stc"
    name: str
    general_gb: int | None = Field(ge=0)  # None = unlimited ("U" in the CSV)
    social_gb: int | None = Field(ge=0)
    price_halala: int = Field(gt=0)
    source_id: str

    @field_validator("general_gb", "social_gb", mode="before")
    @classmethod
    def _unlimited(cls, value):
        return None if value == "U" else value

    @property
    def general_mb(self) -> int:
        return _to_mb(self.general_gb)

    @property
    def social_mb(self) -> int:
        return _to_mb(self.social_gb)


class Plan(_Offer):
    plan_id: str
    category: Literal["voice", "data"] = "voice"
    cycle_days: int = Field(gt=0)
    social_fallback_to_general: bool
    plan_before_addons: bool = True
    carryover_general: bool = False
    social_scope: Literal["full", "partial"] = "full"
    promo_bonus_general_gb: int = 0
    promo_bonus_social_gb: int = 0
    new_customers_only: bool = False
    note: str = ""


class Addon(_Offer):
    addon_id: str
    validity_days: int = Field(gt=0)
    includes_minutes: bool


class OperatorRules(BaseModel):
    social_fallback_to_general: bool
    plan_before_addons: bool
    social_apps: list[str]
    payg_halala_per_mb: int | None


class Catalog(BaseModel):
    """The offers of ONE operator."""

    operator: Operator
    rules: OperatorRules
    plans: dict[str, Plan]
    addons: dict[str, Addon]


def _read(path: Path, model: type[_Offer], key: str, **shared) -> dict:
    items = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            item = model(**row, **shared)
            item_id = getattr(item, key)
            if item_id in items:
                raise ValueError(f"duplicate {key} in {path}: {item_id}")
            items[item_id] = item
    return items


RULE_OVERRIDABLE = ("social_fallback_to_general", "plan_before_addons")


def load(operator: Operator, directory: Path = CATALOG_DIR, rule_overrides: dict | None = None) -> Catalog:
    """rule_overrides: replace ASSUMED rules for a sensitivity run, e.g. {"social_fallback_to_general": False}."""
    folder = directory / operator
    raw = yaml.safe_load((folder / "rules.yaml").read_text(encoding="utf-8"))
    for key, value in (rule_overrides or {}).items():
        if key not in RULE_OVERRIDABLE:
            raise ValueError(f"rule_overrides: {key} is not one of {RULE_OVERRIDABLE}")
        raw[key] = value
    rules = OperatorRules(**raw)
    return Catalog(
        operator=operator,
        rules=rules,
        plans=_read(folder / "plans.csv", Plan, "plan_id", operator=operator,
                    social_fallback_to_general=rules.social_fallback_to_general,
                    plan_before_addons=rules.plan_before_addons),
        addons=_read(folder / "addons.csv", Addon, "addon_id", operator=operator),
    )


def load_all(directory: Path = CATALOG_DIR, rule_overrides: dict | None = None) -> dict[str, Catalog]:
    return {op: load(op, directory, rule_overrides) for op in get_args(Operator)}

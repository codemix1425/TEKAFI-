"""Plan rules engine: how demand turns into served usage, balances and deficit.

Rules and their sources are documented in docs/assumptions.md (A2-A7).
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from takfi.catalog import Addon, Plan

GENERAL = "general"
SOCIAL = "social"


@dataclass
class Grant:
    grant_id: str
    source: str  # "carry" | "plan" | "addon"
    kind: str  # GENERAL | SOCIAL
    remaining_mb: int
    starts_at: datetime
    expires_at: datetime  # exclusive

    def active(self, t: datetime) -> bool:
        return self.starts_at <= t < self.expires_at


@dataclass(frozen=True)
class Debit:
    grant_id: str
    usage_kind: str  # which demand consumed it
    mb: int


@dataclass(frozen=True)
class PeriodResult:
    period_start: datetime
    general_demand_mb: int
    social_demand_mb: int
    general_served_mb: int
    social_served_mb: int
    general_balance_mb: int
    social_balance_mb: int
    debits: tuple[Debit, ...]

    @property
    def general_deficit_mb(self) -> int:
        return self.general_demand_mb - self.general_served_mb

    @property
    def social_deficit_mb(self) -> int:
        return self.social_demand_mb - self.social_served_mb

    @property
    def deficit_mb(self) -> int:
        return self.general_deficit_mb + self.social_deficit_mb


@dataclass
class Wallet:
    """All allowance grants of one subscription, plus depletion bookkeeping."""

    social_fallback: bool = True
    plan_before_addons: bool = True
    operator: str | None = None  # set by start_cycle
    grants: list[Grant] = field(default_factory=list)
    depleted_at: dict[str, datetime] = field(default_factory=dict)  # per kind, current cycle
    first_deficit_at: datetime | None = None  # current cycle
    _counter: int = 0

    def start_cycle(self, plan: Plan, start: datetime) -> datetime:
        """Renew: drop old plan grants, add new ones. Returns renewal time.

        With plan.carryover_general, unused general data of the previous plan grant is kept
        for one more cycle. Call this only for the next cycle of the same plan.
        """
        leftover = 0
        if plan.carryover_general:
            leftover = sum(g.remaining_mb for g in self.grants if g.source == "plan" and g.kind == GENERAL)
        renewal = start + timedelta(days=plan.cycle_days)
        self.operator = plan.operator
        self.social_fallback = plan.social_fallback_to_general
        self.plan_before_addons = plan.plan_before_addons
        self.grants = [g for g in self.grants if g.source == "addon" and g.expires_at > start]
        self._add("carry", GENERAL, leftover, start, renewal)
        self._add("plan", GENERAL, plan.general_mb, start, renewal)
        self._add("plan", SOCIAL, plan.social_mb, start, renewal)
        self.depleted_at = {}
        self.first_deficit_at = None
        return renewal

    def add_addon(self, addon: Addon, purchased_at: datetime) -> datetime:
        if addon.operator != self.operator:
            raise ValueError(f"{addon.addon_id} is a {addon.operator} add-on, subscription is {self.operator}")
        expires = purchased_at + timedelta(days=addon.validity_days)
        self._add("addon", GENERAL, addon.general_mb, purchased_at, expires)
        self._add("addon", SOCIAL, addon.social_mb, purchased_at, expires)
        # a refilled kind is no longer depleted
        for kind, mb in ((GENERAL, addon.general_mb), (SOCIAL, addon.social_mb)):
            if mb:
                self.depleted_at.pop(kind, None)
        return expires

    def balance_mb(self, kind: str, t: datetime) -> int:
        return sum(g.remaining_mb for g in self.grants if g.kind == kind and g.active(t))

    def consume(self, t: datetime, general_demand_mb: int, social_demand_mb: int) -> PeriodResult:
        if general_demand_mb < 0 or social_demand_mb < 0:
            raise ValueError("demand must be non-negative")
        debits: list[Debit] = []
        # direct draws first, so social overflow never takes data that general demand needs
        general = self._draw(t, GENERAL, GENERAL, general_demand_mb, debits)
        social = self._draw(t, SOCIAL, SOCIAL, social_demand_mb, debits)
        if self.social_fallback:
            social += self._draw(t, GENERAL, SOCIAL, social_demand_mb - social, debits)

        result = PeriodResult(
            period_start=t,
            general_demand_mb=general_demand_mb,
            social_demand_mb=social_demand_mb,
            general_served_mb=general,
            social_served_mb=social,
            general_balance_mb=self.balance_mb(GENERAL, t),
            social_balance_mb=self.balance_mb(SOCIAL, t),
            debits=tuple(debits),
        )
        for kind, left in ((GENERAL, result.general_balance_mb), (SOCIAL, result.social_balance_mb)):
            if left == 0:
                self.depleted_at.setdefault(kind, t)
        if result.deficit_mb > 0 and self.first_deficit_at is None:
            self.first_deficit_at = t
        return result

    def _add(self, source: str, kind: str, mb: int, start: datetime, expires: datetime) -> None:
        if mb == 0:
            return
        self._counter += 1
        self.grants.append(Grant(f"g{self._counter}", source, kind, mb, start, expires))

    def _draw(self, t: datetime, kind: str, usage_kind: str, wanted: int, debits: list[Debit]) -> int:
        # carried-over data first, then plan / add-ons per operator rule, nearest expiry first
        order = ("carry", "plan", "addon") if self.plan_before_addons else ("carry", "addon", "plan")
        usable = sorted(
            (g for g in self.grants if g.kind == kind and g.active(t) and g.remaining_mb),
            key=lambda g: (order.index(g.source), g.expires_at),
        )
        taken = 0
        for grant in usable:
            if taken == wanted:
                break
            mb = min(grant.remaining_mb, wanted - taken)
            grant.remaining_mb -= mb
            taken += mb
            debits.append(Debit(grant.grant_id, usage_kind, mb))
        return taken

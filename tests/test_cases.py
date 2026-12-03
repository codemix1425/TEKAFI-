from takfi import catalog
from takfi.generator.cases import OPERATORS, build


def test_three_reproducible_consistent_cases_per_plan():
    for op in OPERATORS:
        results = build(op)
        assert len(results) == 3 * len(catalog.load(op).plans)
        assert [s for s, _ in results] == [s for s, _ in build(op)]
        for summary, records in results:
            assert summary["operator"] == op
            assert len(records) == 4 * summary["cycle_days"]
            for r in records:
                assert 0 <= r["general_served_mb"] <= r["general_demand_mb"]
                assert 0 <= r["social_served_mb"] <= r["social_demand_mb"]
                assert r["deficit_mb"] == (r["general_demand_mb"] + r["social_demand_mb"]
                                           - r["general_served_mb"] - r["social_served_mb"])
                assert r["general_balance_mb"] >= 0

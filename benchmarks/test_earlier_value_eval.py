"""Offline gate for the hint that names an older value: both sets, few streams."""

from __future__ import annotations

from benchmarks import earlier_value_eval as bench


def test_the_same_number_gives_the_same_stream() -> None:
    assert bench.service_stream(1) == bench.service_stream(1)
    assert bench.service_stream(1) != bench.service_stream(2)


def test_a_hint_counts_as_right_only_for_another_value_of_the_same_thing() -> None:
    new = bench.Write("", ("mail relay", "log level"), "info")
    old = bench.Write("", ("mail relay", "log level"), "debug")
    other = bench.Write("", ("auth proxy", "log level"), "debug")

    assert bench._judge(new, old, True)["found"] == 1
    assert bench._judge(new, old, False)["extra"] == 1
    for wrong in (new, other):
        assert bench._judge(new, wrong, True)["right"] == 0
        assert bench._judge(new, wrong, True)["hints"] == 1
    assert +bench._judge(new, None, True) == {"writes": 1, "changes": 1}


def test_the_hints_stay_as_good_as_when_they_were_measured() -> None:
    result = bench.evaluate(streams=3)

    # Measured: 0.864, 0.633 and 10.0 on the pairs; 0.925, 0.645 and 16.8 on the
    # services (0.970, 0.649 and 18.7 with all twelve streams).
    pairs, services = result["pairs"], result["services"]
    assert (pairs["writes"], pairs["changes"]) == (60, 30)
    assert pairs["right"] >= 0.8 and pairs["found"] >= 0.6
    assert pairs["per_100_other"] <= 14
    assert services["writes"] > 200 and services["changes"] > 90
    assert services["right"] >= 0.9 and services["found"] >= 0.6
    assert services["per_100_other"] <= 20

"""Unit tests for the patrol dispatch probability engine and stall selection."""
import itertools
import random

import pytest

from src.domain.patrol import (
    choose_stall, dispatch_reason, feasible_totals, posterior_empty, total_feasible,
)


def brute_posterior(probs, total):
    """Enumerate all 2^n stall assignments to compute conditional marginals."""
    count = len(probs)
    numerator = [0.0] * count
    denominator = 0.0
    for bits in itertools.product((0, 1), repeat=count):
        if sum(bits) != total:
            continue
        weight = 1.0
        for bit, prob in zip(bits, probs):
            weight *= prob if bit else 1 - prob
        denominator += weight
        for i, bit in enumerate(bits):
            if bit:
                numerator[i] += weight
    return [value / denominator for value in numerator]


def test_posterior_matches_brute_force():
    rng = random.Random(20261206)
    for _ in range(40):
        count = rng.randint(1, 9)
        probs = [round(rng.uniform(0.02, 0.98), 4) for _ in range(count)]
        total = rng.randint(0, count)
        expected = brute_posterior(probs, total)
        actual = posterior_empty(probs, total)
        assert actual == pytest.approx(expected, abs=1e-9)
        assert sum(actual) == pytest.approx(total, abs=1e-9)


def test_posterior_degenerate_probabilities():
    probs = [0.0, 1.0, 0.5, 0.5]
    # One stall is certainly occupied and one certainly empty.
    assert posterior_empty(probs, 1) == [0.0, 1.0, 0.0, 0.0]
    assert posterior_empty(probs, 2) == [0.0, 1.0, 0.5, 0.5]
    assert posterior_empty(probs, 3) == [0.0, 1.0, 1.0, 1.0]


def test_infeasible_total_rejected():
    assert not total_feasible([0.0, 0.0], 1)
    assert not total_feasible([1.0, 1.0], 1)
    assert not total_feasible([0.5], 2)
    assert not total_feasible([0.5], -1)
    assert total_feasible([0.0, 1.0], 1)
    with pytest.raises(ValueError):
        posterior_empty([0.0, 0.0], 1)


def test_feasible_totals_bitset():
    bits = feasible_totals([0.5, 1.0, 0.0, 0.25], 4)
    reachable = {k for k in range(5) if (bits >> k) & 1}
    assert reachable == {1, 2, 3}


def test_posterior_sums_to_total_on_larger_roster():
    rng = random.Random(7)
    probs = [rng.uniform(0.05, 0.95) for _ in range(120)]
    posterior = posterior_empty(probs, 57)
    assert sum(posterior) == pytest.approx(57.0, abs=1e-6)
    assert all(0.0 <= prob <= 1.0 for prob in posterior)


def test_extreme_skew_remains_stable():
    # A naive pmf implementation underflows to zero here; log-space must not.
    probs = [0.999] * 400 + [0.001] * 400
    posterior = posterior_empty(probs, 399)
    assert sum(posterior) == pytest.approx(399.0, abs=1e-6)
    assert posterior[0] > 0.9
    assert posterior[-1] < 0.01


def test_empty_roster():
    assert posterior_empty([], 0) == []
    with pytest.raises(ValueError):
        posterior_empty([], 1)


def test_choose_stall_strategies():
    candidates = [("a", 0.2), ("b", 0.9), ("c", 0.55), ("d", 0.4)]
    chosen, runner_up = choose_stall(candidates, "standby")
    assert chosen == ("b", 0.9)
    assert runner_up == ("c", 0.55)
    chosen, _ = choose_stall(candidates, "queue")
    assert chosen == ("c", 0.55)
    with pytest.raises(ValueError):
        choose_stall(candidates, "unknown")
    with pytest.raises(ValueError):
        choose_stall([], "standby")


def test_choose_stall_tie_break_by_stall_id():
    chosen, _ = choose_stall([("b", 0.5), ("a", 0.5)], "standby")
    assert chosen == ("a", 0.5)
    # Both stalls are equally uncertain (0.1 from 0.5); the lower stall id wins.
    chosen, _ = choose_stall([("b", 0.4), ("a", 0.6)], "queue")
    assert chosen == ("a", 0.6)


def test_dispatch_reason_contents():
    reason = dispatch_reason(
        "standby", ("s1", 0.8), ("s2", 0.6),
        empty_total=5, empty_remaining=4, open_stalls=9, candidates=7, reports=2,
    )
    assert reason["rule"] == "max_empty_probability"
    assert reason["runner_up"] == {"stall_id": "s2", "probability": 0.6}
    assert reason["empty_remaining"] == 4
    assert "s1" in reason["summary"]
    solo = dispatch_reason(
        "queue", ("s1", 0.5), None,
        empty_total=1, empty_remaining=1, open_stalls=1, candidates=1, reports=0,
    )
    assert solo["rule"] == "closest_to_half"
    assert solo["runner_up"] is None


def test_late_reports_recompute_remaining():
    """After late check records arrive, remaining posteriors sum to the remaining total."""
    probs = [0.7, 0.4, 0.6, 0.3, 0.9, 0.2]
    # Late records: stall 0 checked empty, stall 5 checked occupied.
    remaining = probs[1:5]
    posterior = posterior_empty(remaining, 3 - 1)
    assert sum(posterior) == pytest.approx(2.0, abs=1e-9)
    # Stalls still on the way stay in the conditioning ensemble.
    assert len(posterior) == 4

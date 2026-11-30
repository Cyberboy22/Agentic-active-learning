#!/usr/bin/env python3
"""Tests for the posterior shortlist.

The module exists to fix one measured defect: recall of the true top-k *falling*
as the budget rises, because a noisy estimator lets lucky readings displace real
hits. These tests check the mechanism that is supposed to fix it, and -- more
importantly -- check that fixing it did not quietly soften the metric.

The test that matters most is the last kind: the original harshness property
(`measuring` a hit is not `recognising` it) has to survive the new policy. A
posterior that smuggles unconfirmed compounds into the shortlist, or that lets a
model overrule the evidence, would score better and mean less.

Run: python tests/test_shortlist.py   (or pytest -q)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.evaluators import MultiFidelityOracle, ladder_for_target  # noqa: E402
from src.metrics import recall_at, shortlist  # noqa: E402
from src.objectives.screening import VirtualScreeningObjective  # noqa: E402
from src.screening_campaign import run_screening_campaign  # noqa: E402
from src.shortlist import (  # noqa: E402
    POLICIES,
    _precision,
    build_shortlist,
    calibration,
    compute_posteriors,
    score_all_policies,
    unbiased_z_estimates,
)

_CACHE: dict = {}
CONFIRMING = {"docking", "cofolding", "assay"}


def small_objective(target: str = "cdk2") -> VirtualScreeningObjective:
    if target not in _CACHE:
        _CACHE[target] = VirtualScreeningObjective(target, n_decoys=600)
    return _CACHE[target]


# -- the arithmetic --------------------------------------------------------

def test_precision_rises_with_fidelity_and_is_finite_at_one():
    """An assay must dominate the posterior without dividing by zero."""
    taus = [_precision(r) for r in (0.1, 0.4, 0.7, 0.9, 0.99, 1.0)]
    assert all(b > a for a, b in zip(taus, taus[1:])), f"not monotone: {taus}"
    assert np.isfinite(taus[-1]), "fidelity 1.0 produced a non-finite precision"
    assert taus[-1] > 1e5, "an assay should carry overwhelming precision"


def test_unbiased_estimates_recover_the_truth_in_expectation():
    """y/rho is an unbiased estimate of z; pooling many must converge on it."""
    obj = small_objective()
    ladder = ladder_for_target("cdk2")
    oracle = MultiFidelityOracle(obj, ladder, budget=1e9, seed=3)
    idx = list(range(40))
    # Measure the same compounds repeatedly with a mid-fidelity rung.
    for _ in range(60):
        oracle.measure_batch(idx, "docking")

    pooled = unbiased_z_estimates(oracle)
    mu, sigma = oracle.value_mean, oracle.value_sd
    z_true = np.array([(float(obj.true_values[i]) - mu) / sigma for i in idx])
    z_hat = np.array([pooled[i][0] for i in idx])
    err = float(np.mean(np.abs(z_hat - z_true)))
    assert err < 0.25, f"pooled estimates did not converge on the truth (mean |err| {err:.3f})"


def test_a_lower_fidelity_reading_is_shrunk_harder():
    """The whole mechanism in one assertion.

    Same compounds, same seed, one rung each. With a flat prior the posterior
    mean is ``tau/(1+tau) * y/rho`` with ``tau = rho^2/(1-rho^2)``, so the
    spread around the library mean scales as ``rho/(1+...)`` -- a poorer method
    gets pulled further toward the mean. Measuring with a near-useless rung
    should therefore produce a posterior that barely commits to anything.
    """
    obj = small_objective()
    ladder = ladder_for_target("cdk2")
    idx = list(range(60))

    spreads = {}
    for rung in ("retrieval", "docking"):
        oracle = MultiFidelityOracle(obj, ladder, budget=1e9, seed=0)
        oracle.measure_batch(idx, rung)
        posteriors, _ = compute_posteriors(oracle, obj, use_prior=False, seed=0)
        mu = oracle.value_mean
        spreads[rung] = float(np.std([p.posterior_mean - mu for p in posteriors.values()]))

    assert spreads["retrieval"] < spreads["docking"], (
        f"a near-useless rung was not shrunk harder than docking "
        f"(retrieval {spreads['retrieval']:.3f} vs docking {spreads['docking']:.3f})"
    )


def test_more_evidence_makes_the_posterior_more_confident():
    """The converse, so the test above cannot pass for the wrong reason.

    Adding a second rung on the same compounds adds precision: the posterior
    should commit *further* from the prior, not less. Getting this backwards is
    exactly the mistake that makes shrinkage look like a bug.
    """
    obj = small_objective()
    ladder = ladder_for_target("cdk2")
    idx = list(range(60))

    one = MultiFidelityOracle(obj, ladder, budget=1e9, seed=0)
    one.measure_batch(idx, "docking")
    two = MultiFidelityOracle(obj, ladder, budget=1e9, seed=0)
    two.measure_batch(idx, "docking")
    two.measure_batch(idx, "retrieval")

    sd_one = float(np.mean([p.posterior_std for p in
                            compute_posteriors(one, obj, use_prior=False, seed=0)[0].values()]))
    sd_two = float(np.mean([p.posterior_std for p in
                            compute_posteriors(two, obj, use_prior=False, seed=0)[0].values()]))
    assert sd_two < sd_one, (
        f"a second measurement did not reduce posterior uncertainty "
        f"({sd_two:.4f} vs {sd_one:.4f})"
    )


def test_an_assay_pins_the_posterior_to_the_truth():
    obj = small_objective()
    ladder = ladder_for_target("cdk2")
    oracle = MultiFidelityOracle(obj, ladder, budget=1e9, seed=0)
    idx = list(range(40))
    oracle.measure_batch(idx, "retrieval")   # noisy evidence first
    oracle.measure_batch(idx, "assay")       # then ground truth

    posteriors, _ = compute_posteriors(oracle, obj, use_prior=True, seed=0)
    truth = np.asarray(obj.true_values, dtype=float)
    err = float(np.mean([abs(posteriors[i].posterior_mean - truth[i]) for i in idx]))
    scale = float(truth.std())
    assert err < 0.05 * scale, f"an assay did not dominate the posterior (mean err {err:.4f})"


# -- the policies ----------------------------------------------------------

def test_raw_policy_reproduces_the_original_shortlist_exactly():
    """Regression guard: the default rule must not have moved."""
    obj = small_objective()
    res = run_screening_campaign(objective=obj, planner="cascade", budget=90.0,
                                 n_rounds=10, seed=2, verbose=False)
    oracle = MultiFidelityOracle(obj, ladder_for_target("cdk2"), budget=1e9, seed=0)
    oracle.measure_batch(list(range(50)), "docking")
    oracle.measure_batch(list(range(20, 70)), "retrieval")

    old = shortlist(oracle, 25, CONFIRMING)
    new = build_shortlist(oracle, obj, 25, policy="raw").indices
    assert old == new, "the 'raw' policy no longer matches metrics.shortlist"
    assert res.metrics["shortlist_policy"] == "raw", "default policy changed"


def test_every_policy_returns_only_confirmed_compounds_within_k():
    obj = small_objective()
    oracle = MultiFidelityOracle(obj, ladder_for_target("cdk2"), budget=1e9, seed=1)
    oracle.measure_batch(list(range(300)), "retrieval")   # cannot confirm
    oracle.measure_batch(list(range(40)), "docking")      # can
    confirmed = oracle.confirmed_indices()

    for policy in POLICIES:
        res = build_shortlist(oracle, obj, 25, policy=policy, seed=0)
        assert len(res.indices) <= 25, f"{policy}: shortlist longer than k"
        assert set(res.indices) <= confirmed, (
            f"{policy}: handed over a compound no confirming evaluator ever measured"
        )


def test_posterior_still_scores_zero_when_the_confirming_method_cannot_recognise():
    """The harshness property, re-asserted for every new policy.

    This is the test that keeps the metric meaningful. `recall_at_k` is only
    worth reporting if a campaign that measured all the right compounds with a
    method that cannot tell them apart scores zero. A posterior that leaned on
    the model hard enough to recover them anyway would be reporting the
    surrogate's opinion as a screening result.
    """
    obj = small_objective()
    oracle = MultiFidelityOracle(obj, ladder_for_target("cdk2"), budget=1e9, seed=0)
    target = obj.true_top_k(25)
    oracle.measure_batch(target, "retrieval")          # right compounds, wrong rung
    junk = [i for i in range(len(obj.pool)) if i not in set(int(x) for x in target)][:200]
    oracle.measure_batch(junk, "docking")              # wrong compounds, right rung

    for policy in POLICIES:
        res = build_shortlist(oracle, obj, 25, policy=policy, seed=0)
        got = recall_at(res.indices, target)
        assert got == 0.0, (
            f"{policy}: scored {got:.3f} for compounds it never confirmed -- "
            "the shortlist policy has softened the metric"
        )


def test_policy_comparison_is_paired_on_identical_evidence():
    """All policies must be scored without re-running anything."""
    obj = small_objective()
    res = run_screening_campaign(objective=obj, planner="always_docking", budget=120.0,
                                 n_rounds=10, top_k=10, seed=5, verbose=False,
                                 score_every_shortlist_policy=True)
    table = res.metrics["by_shortlist_policy"]
    assert set(table) == set(POLICIES), f"missing policies: {set(POLICIES) - set(table)}"
    assert abs(table["raw"]["recall_at_k"] - res.metrics["recall_at_k"]) < 1e-12, (
        "the 'raw' entry disagrees with the headline it is supposed to reproduce"
    )
    for policy, row in table.items():
        assert 0.0 <= row["recall_at_k"] <= 1.0, f"{policy}: recall out of range"


def test_flat_prior_cannot_reorder_a_single_evaluator_campaign():
    """A sanity check on the arithmetic, and an honest limit on the ablation.

    With one evaluator every reading shares the same rho, so shrinking by
    fidelity is a monotone transform and cannot change the ranking. If
    `posterior_flat` ever differs from `raw` here, the shrinkage is not doing
    what the derivation says it does.
    """
    obj = small_objective()
    oracle = MultiFidelityOracle(obj, ladder_for_target("cdk2"), budget=1e9, seed=7)
    oracle.measure_batch(list(range(120)), "docking")

    raw = build_shortlist(oracle, obj, 20, policy="raw").indices
    flat = build_shortlist(oracle, obj, 20, policy="posterior_flat").indices
    assert raw == flat, "flat-prior shrinkage reordered a single-fidelity campaign"


def test_the_prior_cannot_be_more_confident_than_one_confirming_measurement():
    """The floor has to mean what its comment says it means.

    An earlier version floored the prior's standard deviation at 0.15, which is
    precision 44 against a docking measurement's 2.6 -- seventeen docking runs
    of confidence, from a model fitted on those same runs. At that setting
    "rank by the posterior" is very nearly "rank by the surrogate", which is a
    different claim. This pins the floor to the arithmetic it is supposed to
    follow.
    """
    from src.evaluators import DEFAULT_LADDER
    from src.shortlist import PRIOR_SD_FLOOR, _precision

    dock = next(e for e in DEFAULT_LADDER if e.name == "docking")
    one_measurement = _precision(dock.fidelity)
    prior_precision = 1.0 / PRIOR_SD_FLOOR ** 2
    assert prior_precision <= one_measurement * 1.5, (
        f"the prior carries precision {prior_precision:.2f} against a single docking "
        f"measurement's {one_measurement:.2f} -- it would overrule the evidence rather "
        f"than inform it")


def test_a_tighter_prior_floor_moves_the_posterior_toward_the_model():
    """The knob does something, and in the direction the comment claims."""
    obj = small_objective()
    oracle = MultiFidelityOracle(obj, ladder_for_target("cdk2"), budget=1e9, seed=1)
    oracle.measure_batch(list(range(100)), "docking")

    loose, _ = compute_posteriors(oracle, obj, seed=0, prior_sd_floor=2.0)
    tight, _ = compute_posteriors(oracle, obj, seed=0, prior_sd_floor=0.1)
    drift_loose = float(np.mean([abs(p.posterior_mean - p.prior_mean) for p in loose.values()]))
    drift_tight = float(np.mean([abs(p.posterior_mean - p.prior_mean) for p in tight.values()]))
    assert drift_tight < drift_loose, (
        f"a tighter prior did not pull the posterior toward the model "
        f"({drift_tight:.3f} vs {drift_loose:.3f})")


def test_calibration_returns_coverage_in_range():
    obj = small_objective()
    oracle = MultiFidelityOracle(obj, ladder_for_target("cdk2"), budget=1e9, seed=0)
    oracle.measure_batch(list(range(80)), "docking")
    cov = calibration(oracle, obj, seed=0)
    assert cov["n"] == 80
    for level in (50, 80, 95):
        assert 0.0 <= cov[f"coverage_{level}"] <= 1.0


def test_score_all_policies_runs_on_a_campaign_with_no_confirmations():
    """A campaign that confirmed nothing has nothing to hand over -- not a crash."""
    obj = small_objective()
    oracle = MultiFidelityOracle(obj, ladder_for_target("cdk2"), budget=1e9, seed=0)
    oracle.measure_batch(list(range(30)), "retrieval")
    table = score_all_policies(oracle, obj, 10, seed=0)
    for policy, row in table.items():
        assert row["shortlist_size"] == 0, f"{policy}: invented a shortlist from nothing"
        assert row["recall_at_k"] == 0.0


def _run_all() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} shortlist tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())

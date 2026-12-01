#!/usr/bin/env python3
"""Tests for the test of the simulator's core assumption.

`evaluators.py` models every method as a noisy view of one shared truth:

    y = rho * z + sqrt(1 - rho^2) * noise

Under that model a cheap method is a *blurrier copy* of an expensive one. Two
methods cannot be right about different compounds; one is simply vaguer. If
real methods do not behave that way, then every negative result in this
repository -- method selection, portfolio allocation, phase switching -- may be
an artefact of the model rather than a finding about the world.

`src/disagreement.py` decides which it is, and the decisive move is this: fit
the residual of one method against the other **from molecular features**. If
the disagreement is independent noise, nothing about a molecule can predict it
and held-out R^2 sits at zero. If the disagreement is systematic, it can be
predicted, and the shared-truth model is wrong.

These tests build both worlds by hand, where the answer is known in advance,
so the analysis is validated before it is pointed at real docking scores.

Run: python tests/test_disagreement.py   (or pytest -q)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.disagreement import analyse_disagreement  # noqa: E402


def shared_truth_world(n=600, rho_a=0.9, rho_b=0.7, seed=0):
    """Exactly what evaluators.py assumes: two noisy views of one truth."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 12))
    z = features @ rng.normal(size=12)
    z = (z - z.mean()) / z.std()
    a = rho_a * z + np.sqrt(1 - rho_a**2) * rng.normal(size=n)
    b = rho_b * z + np.sqrt(1 - rho_b**2) * rng.normal(size=n)
    return features, a, b


def systematic_world(n=600, seed=0):
    """Two methods with different *biases*, not merely different noise.

    Method B overweights one structural feature -- the way a scoring function
    with a stronger hydrophobic term would. The disagreement is then a
    function of the molecule, which is precisely what the shared-truth model
    says cannot happen.
    """
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 12))
    w = rng.normal(size=12)
    z = features @ w
    z = (z - z.mean()) / z.std()
    a = 0.9 * z + 0.3 * rng.normal(size=n)
    b = 0.9 * z + 1.2 * features[:, 3] + 0.3 * rng.normal(size=n)
    return features, a, b


def test_a_shared_truth_world_is_reported_as_consistent():
    features, a, b = shared_truth_world()
    out = analyse_disagreement(a, b, features, seed=0)
    assert not out["systematic"], (
        f"flagged pure noise as systematic (held-out R^2 {out['residual_r2']:.3f})")
    assert out["residual_r2"] < 0.1, (
        f"residual R^2 {out['residual_r2']:.3f} on data built from the noise model; "
        f"the analysis is finding structure that is not there")


def test_a_systematic_world_is_detected():
    features, a, b = systematic_world()
    out = analyse_disagreement(a, b, features, seed=0)
    assert out["systematic"], (
        f"missed a feature-dependent bias (held-out R^2 {out['residual_r2']:.3f})")
    assert out["residual_r2"] > 0.2, (
        f"residual R^2 only {out['residual_r2']:.3f} where a whole feature drives "
        f"the disagreement")


def test_identical_methods_show_no_disagreement():
    features, a, _ = shared_truth_world()
    out = analyse_disagreement(a, a.copy(), features, seed=0)
    assert out["pearson"] > 0.999
    assert not out["systematic"]


def test_rank_disagreement_is_reported():
    """Correlation can look fine while the ranking -- what screening uses -- does not."""
    features, a, b = shared_truth_world(rho_b=0.4)
    out = analyse_disagreement(a, b, features, seed=0)
    assert 0.0 <= out["spearman"] <= 1.0
    assert out["spearman"] < out["pearson"] + 0.05
    assert "top_k_overlap" in out and 0.0 <= out["top_k_overlap"] <= 1.0


def test_implied_fidelity_is_recovered_on_a_shared_truth_world():
    """If the model holds, the analysis should back out the rho it was built with."""
    features, a, b = shared_truth_world(rho_a=0.9, rho_b=0.7, seed=3)
    out = analyse_disagreement(a, b, features, seed=0)
    # corr(a,b) = rho_a * rho_b under the shared-truth model.
    assert abs(out["pearson"] - 0.9 * 0.7) < 0.12, (
        f"observed correlation {out['pearson']:.3f}, model predicts "
        f"{0.9 * 0.7:.3f} -- the analysis disagrees with the generator")


def test_verdict_is_a_sentence_a_reader_can_act_on():
    features, a, b = systematic_world()
    out = analyse_disagreement(a, b, features, seed=0)
    assert isinstance(out["verdict"], str) and len(out["verdict"]) > 40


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
    print(f"\n{len(tests) - failed}/{len(tests)} disagreement tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())

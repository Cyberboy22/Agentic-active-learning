#!/usr/bin/env python3
"""Tests for the calibrated cost models.

Two things need guarding here, and they pull in opposite directions.

The first is **reproducibility**: adding a literature-calibrated ladder must not
move a single number this repository has already reported. The synthetic ladder
has to stay byte-identical, and the default has to stay synthetic, or every
earlier result silently becomes uncheckable.

The second is that the new ladder has to actually be different in the way it
claims -- a much larger cost ratio, and a co-folding rung whose accuracy
responds to what it is pointed at. A cost model that merely renamed the old
numbers would pass the first test and be worthless.

Run: python tests/test_cost_models.py   (or pytest -q)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.cost_models import (  # noqa: E402
    COST_MODELS,
    LITERATURE,
    SYNTHETIC,
    batch_homogeneity,
    get_cost_model,
    ladder_for,
    literature_model,
)
from src.evaluators import DEFAULT_LADDER, Evaluator, ladder_for_target  # noqa: E402
from src.objectives.screening import VirtualScreeningObjective  # noqa: E402
from src.pool import build_pool, bundled_decoys  # noqa: E402
from src.screening_campaign import run_screening_campaign  # noqa: E402

_CACHE: dict = {}


def small_objective(target: str = "cdk2") -> VirtualScreeningObjective:
    if target not in _CACHE:
        _CACHE[target] = VirtualScreeningObjective(target, n_decoys=500)
    return _CACHE[target]


# -- reproducibility -------------------------------------------------------

def test_synthetic_ladder_is_byte_identical_to_the_original():
    """The old results must still reproduce, not merely look similar."""
    for target in ("egfr", "cdk2", "cmet", "egfr#1", "cdk2#0"):
        old = ladder_for_target(target, DEFAULT_LADDER)
        new = ladder_for(target, "synthetic")
        assert [e.name for e in old] == [e.name for e in new]
        for a, b in zip(old, new):
            assert a.cost == b.cost, f"{target}/{a.name}: cost moved {a.cost} -> {b.cost}"
            assert abs(a.fidelity - b.fidelity) < 1e-12, (
                f"{target}/{a.name}: fidelity moved {a.fidelity} -> {b.fidelity}")


def test_synthetic_is_the_default_everywhere():
    res = run_screening_campaign(objective=small_objective(), planner="always_docking",
                                 budget=60.0, n_rounds=5, seed=0, verbose=False)
    assert res.manifest.config["cost_model"] == "synthetic"
    assert res.manifest.config["shortlist_policy"] == "raw"


def test_a_zero_slope_ladder_measures_exactly_as_before():
    """Phase-dependent fidelity must be inert unless a model asks for it."""
    ev = Evaluator("x", cost=1.0, fidelity=0.8, fidelity_slope=0.0)
    assert ev.fidelity_for(None) == ev.fidelity_for(0.0) == ev.fidelity_for(1.0)
    rng_a = np.random.default_rng(0)
    rng_b = np.random.default_rng(0)
    a = [ev.measure(z, rng_a) for z in np.linspace(-2, 2, 50)]
    b = [ev.measure(z, rng_b, homogeneity=0.9) for z in np.linspace(-2, 2, 50)]
    assert a == b, "a zero-slope evaluator changed its output when given a homogeneity"


# -- the new ladder is genuinely different ---------------------------------

def test_literature_cost_ratio_is_far_above_eight():
    """The claim that motivated the whole recalibration."""
    rungs = {r.name: r for r in LITERATURE.rungs}
    ratio = rungs["cofolding"].cost / rungs["docking"].cost
    assert ratio > 15.0, (
        f"co-folding priced at {ratio:.1f}x docking; the published throughput figures "
        f"(~74-100 GPU-s/compound against a seconds-long CPU docking run) put it far above "
        f"the 8x the synthetic ladder assumed")
    synthetic_ratio = ({r.name: r for r in SYNTHETIC.rungs}["cofolding"].cost
                       / {r.name: r for r in SYNTHETIC.rungs}["docking"].cost)
    assert ratio > synthetic_ratio * 2, "the recalibration barely moved the ratio"


def test_price_ratio_moves_only_the_gpu_rung():
    cheap = literature_model(price_ratio=1.0)
    dear = literature_model(price_ratio=8.0)
    cheap_r = {r.name: r for r in cheap.rungs}
    dear_r = {r.name: r for r in dear.rungs}
    assert dear_r["cofolding"].cost > cheap_r["cofolding"].cost * 7
    for name in ("retrieval", "ml_score", "docking", "assay"):
        assert cheap_r[name].cost == dear_r[name].cost, (
            f"{name} should not depend on GPU pricing")


def test_cofolding_improves_on_a_focused_batch_and_docking_does_not():
    """The structural claim the 2026 benchmarks support."""
    lad = {e.name: e for e in ladder_for("egfr", "literature")}
    diverse, focused = 0.0, 1.0
    cof_gain = lad["cofolding"].fidelity_for(focused) - lad["cofolding"].fidelity_for(diverse)
    dock_gain = lad["docking"].fidelity_for(focused) - lad["docking"].fidelity_for(diverse)
    assert cof_gain > 0.1, f"co-folding did not improve on a congeneric batch ({cof_gain:+.3f})"
    assert dock_gain < 0.0, f"docking did not degrade within a series ({dock_gain:+.3f})"


def test_fidelity_slope_is_centred_not_shifted():
    """A slope must tilt the ladder, not quietly make a rung better overall."""
    ev = Evaluator("c", cost=1.0, fidelity=0.6, fidelity_slope=0.4)
    assert abs(ev.fidelity_for(0.5) - 0.6) < 1e-12
    assert abs((ev.fidelity_for(0.0) + ev.fidelity_for(1.0)) / 2 - 0.6) < 1e-12


def test_effective_fidelity_is_what_gets_recorded():
    """The surrogate and the posterior must weight what a measurement was worth."""
    from src.evaluators import MultiFidelityOracle

    obj = small_objective()
    ladder = [Evaluator("probe", cost=1.0, fidelity=0.6, confirms=True, fidelity_slope=0.4)]
    oracle = MultiFidelityOracle(obj, ladder, budget=1e9, seed=0)
    oracle.measure_batch([0, 1, 2], "probe", homogeneity=1.0)
    oracle.measure_batch([3, 4, 5], "probe", homogeneity=0.0)
    high = [o.fidelity for o in oracle.observations[:3]]
    low = [o.fidelity for o in oracle.observations[3:]]
    assert all(h > 0.6 for h in high), f"focused batch recorded nominal fidelity: {high}"
    assert all(ll < 0.6 for ll in low), f"diverse batch recorded nominal fidelity: {low}"


# -- homogeneity -----------------------------------------------------------

def test_homogeneity_is_one_for_copies_and_falls_with_spread():
    pool = build_pool(bundled_decoys(200))
    feats = pool.features
    identical = batch_homogeneity(np.vstack([feats[0], feats[0], feats[0]]), [0, 1, 2])
    assert identical > 0.999, f"identical compounds scored {identical:.4f}"
    spread = batch_homogeneity(feats, list(range(0, 120)))
    assert 0.0 <= spread <= 1.0
    assert spread < identical, "a diverse batch was not less homogeneous than copies"


def test_homogeneity_of_a_single_compound_is_defined():
    pool = build_pool(bundled_decoys(50))
    assert batch_homogeneity(pool.features, [3]) == 1.0
    assert batch_homogeneity(pool.features, []) == 1.0


# -- provenance ------------------------------------------------------------

def test_every_literature_rung_carries_a_source():
    """A ladder whose numbers cannot be traced is one whose results cannot be checked."""
    for r in LITERATURE.rungs:
        assert r.source.strip(), f"{r.name}: no source recorded"
        assert r.measured.strip(), f"{r.name}: no record of what was measured"
    assert len(LITERATURE.citations) >= 5, "the citation list is too thin to check"


def test_cost_model_is_recorded_in_the_manifest():
    res = run_screening_campaign(objective=small_objective(), planner="always_docking",
                                 budget=40.0, n_rounds=4, seed=0, verbose=False,
                                 cost_model="literature")
    assert res.manifest.config["cost_model"] == "literature"
    # The config hash must change with it, or two different experiments could
    # resume into each other.
    other = run_screening_campaign(objective=small_objective(), planner="always_docking",
                                   budget=40.0, n_rounds=4, seed=0, verbose=False,
                                   cost_model="synthetic")
    assert res.manifest.config_hash != other.manifest.config_hash, (
        "two cost models produced the same config hash")


def test_unknown_cost_model_is_refused():
    try:
        get_cost_model("wishful")
    except ValueError as exc:
        assert "wishful" in str(exc)
    else:
        raise AssertionError("an unknown cost model was accepted")


def test_both_models_run_a_campaign_end_to_end():
    for name in sorted(COST_MODELS):
        res = run_screening_campaign(objective=small_objective(), planner="cascade",
                                     budget=120.0, n_rounds=6, seed=1, verbose=False,
                                     cost_model=name)
        assert res.metrics["cost_spent"] <= 120.0 + 1e-9, f"{name}: overspent"
        assert 0.0 <= res.metrics["recall_at_k"] <= 1.0, f"{name}: recall out of range"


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
    print(f"\n{len(tests) - failed}/{len(tests)} cost-model tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())

#!/usr/bin/env python3
"""Tests for running a campaign against the real docking engine.

The point of this module is one sentence: **the campaign loop should not know
whether it is talking to a noise model or to a docking program.** If that holds,
every planner, acquisition function and provenance record already written works
unchanged on real measurements, and the framework's central claim -- that the
orchestration layer is domain-agnostic -- is demonstrated rather than asserted.

So these tests check the seam, not the chemistry. The chemistry is tested in
`test_docking.py`, which validates the engine by redocking a crystal ligand.

Two properties matter most here and neither is obvious:

* **Real measurements must be cached.** Docking takes seconds, it is
  deterministic for a fixed seed, and an active-learning loop revisits
  compounds. Without a cache a campaign pays repeatedly for an answer it
  already has, and the cost ledger -- which every result in this repository is
  measured against -- becomes fiction.
* **Cost must be measured, not declared.** The whole cost ladder was invented,
  then recalibrated from the literature. Here it can simply be timed.

Run: python tests/test_real_evaluator.py   (or pytest -q)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.real_evaluator import RealDockingObjective, docking_ladder  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "site" / "data"
_OBJ: dict = {}

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1O", "CCOc1ccccc1N",
    "Cc1ccccc1S(=O)(=O)N", "CN1CCN(CC1)c1ccccc1", "OCC1OC(O)C(O)C(O)C1O",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "Clc1ccc(cc1)C(=O)Nc1ccccc1",
]


def objective() -> RealDockingObjective:
    if "obj" not in _OBJ:
        _OBJ["obj"] = RealDockingObjective(
            SMILES, receptor_pdb=DATA / "1iep_receptor.pdb",
            ligand_sdf=DATA / "1iep_ligand.sdf",
            n_conformers=2, n_starts=4, seed=0)
    return _OBJ["obj"]


def test_scores_come_from_the_engine_not_from_noise():
    """Two calls must agree exactly -- a noise model would not."""
    obj = objective()
    a = obj.dock_score(0, "docking_vina")
    b = obj.dock_score(0, "docking_vina")
    assert a == b, f"the same compound scored {a} then {b}"
    assert np.isfinite(a)


def test_the_two_rungs_give_different_answers():
    """If they agree, the ladder is one method wearing two labels."""
    obj = objective()
    va = [obj.dock_score(i, "docking_vina") for i in range(len(SMILES))]
    vd = [obj.dock_score(i, "docking_vinardo") for i in range(len(SMILES))]
    assert va != vd, "vina and vinardo returned identical scores on every compound"


def test_a_repeat_measurement_is_cached_and_free():
    """Without this the cost ledger is fiction."""
    obj = objective()
    obj.dock_score(3, "docking_vina")            # warm
    calls_before = obj.n_dockings
    t0 = time.time()
    obj.dock_score(3, "docking_vina")
    elapsed = time.time() - t0
    assert obj.n_dockings == calls_before, "a cached compound was re-docked"
    assert elapsed < 0.05, f"a cached lookup took {elapsed:.3f}s"


def test_cost_is_measured_rather_than_declared():
    obj = objective()
    obj.dock_score(5, "docking_vina")
    secs = obj.measured_seconds("docking_vina")
    assert secs > 0.0, "no time was recorded for a real docking run"
    assert secs < 120.0, f"implausible recorded time {secs:.1f}s"


def test_the_ladder_exposes_both_rungs_as_confirming():
    ladder = docking_ladder(objective())
    names = [e.name for e in ladder]
    assert "docking_vina" in names and "docking_vinardo" in names
    for e in ladder:
        if e.name.startswith("docking_"):
            assert e.confirms, f"{e.name} cannot confirm a hit, so nothing can be handed over"
        assert e.cost > 0


def test_the_oracle_measures_through_the_real_engine_unchanged():
    """The seam: MultiFidelityOracle must need no modification."""
    from src.evaluators import MultiFidelityOracle

    obj = objective()
    oracle = MultiFidelityOracle(obj, docking_ladder(obj), budget=1e9, seed=0)
    values = oracle.measure_batch([0, 1, 2], "docking_vina")
    assert len(values) == 3
    assert all(np.isfinite(v) for v in values)
    assert len(oracle.observations) == 3
    assert oracle.confirmed_indices() == {0, 1, 2}


def test_the_oracle_returns_each_methods_own_score():
    """The bug the finiteness check above would not catch.

    `Evaluator.measure` is `rho*z + noise`. A real evaluator has fidelity 1.0,
    so that returns the objective's true value exactly -- which means both
    rungs hand back the *same* number and the ladder is one method wearing two
    labels. The campaign would run, every value would be finite, and the
    multi-method claim would be empty.

    So: measuring the same compounds with the two rungs must reproduce what
    the engine returns for each, and the two must differ.
    """
    from src.evaluators import MultiFidelityOracle

    obj = objective()
    ladder = docking_ladder(obj)
    idx = [0, 1, 2, 3]

    oracle = MultiFidelityOracle(obj, ladder, budget=1e9, seed=0)
    via_vina = list(oracle.measure_batch(idx, "docking_vina"))
    via_vinardo = list(oracle.measure_batch(idx, "docking_vinardo"))

    direct_vina = [obj.dock_score(i, "docking_vina") for i in idx]
    direct_vinardo = [obj.dock_score(i, "docking_vinardo") for i in idx]

    assert via_vina == direct_vina, (
        f"the oracle did not return vina's own scores\n  oracle {via_vina}\n"
        f"  engine {direct_vina}")
    assert via_vinardo == direct_vinardo, (
        f"the oracle did not return vinardo's own scores\n  oracle {via_vinardo}\n"
        f"  engine {direct_vinardo}")
    assert via_vina != via_vinardo, (
        "both rungs returned identical values through the oracle -- the ladder is "
        "one method wearing two labels")


def test_a_campaign_runs_end_to_end_on_real_dockings():
    """The whole point. No planner, metric or provenance code changes."""
    from src.screening_campaign import run_screening_campaign

    obj = objective()
    res = run_screening_campaign(
        objective=obj, planner="always_docking", budget=40.0, n_rounds=3,
        top_k=3, seed=0, verbose=False, ladder=docking_ladder(obj))
    assert res.metrics["cost_spent"] <= 40.0 + 1e-9, "overspent on real dockings"
    assert 0.0 <= res.metrics["recall_at_k"] <= 1.0
    assert res.metrics["n_confirmed"] > 0, "no compound was confirmed by real docking"


def test_true_values_are_the_best_real_score_not_an_invention():
    """`true_values` has to mean something on a real objective.

    Elsewhere in this repository the truth is generated. Here it is the best
    score any available method gives a compound -- which is a modelling choice
    and is documented as one, but it must at least be derived from real
    dockings rather than from a distribution.
    """
    obj = objective()
    truth = np.asarray(obj.true_values, dtype=float)
    assert len(truth) == len(SMILES)
    assert np.all(np.isfinite(truth))
    assert truth.std() > 0, "every compound got the same true value"
    assert obj.n_dockings >= len(SMILES), "truth was produced without docking anything"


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
    print(f"\n{len(tests) - failed}/{len(tests)} real-evaluator tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())

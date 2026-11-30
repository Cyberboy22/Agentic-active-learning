#!/usr/bin/env python3
"""Tests for measured docking scores and the tie-aware metric.

Two classes of thing are guarded here.

**The data is what it says it is.** A loader that silently drops rows, or
subsamples in a way that changes the shape of the score distribution, would
make every result downstream wrong in a way no other test would catch. The
scores are real, so they must arrive unaltered.

**The metric change is conservative.** `recall_at_tie_aware` exists because
AutoDock Vina quantises to 0.1 kcal/mol and the synthetic landscapes do not, so
the original metric was partly scoring arbitrary tie-breaks on real data. A new
metric that also moved the synthetic numbers would invalidate every result this
repository has already reported. The equivalence test is the important one here.

These tests skip rather than fail when the dataset is not cached, so a checkout
with no network still runs its suite green.

Run: python tests/test_real_data.py   (or pytest -q)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.metrics import (  # noqa: E402
    recall_at,
    recall_at_tie_aware,
    tie_ambiguity,
    top_k_cutoff,
    true_top_k,
)
from src.objectives.screening import VirtualScreeningObjective  # noqa: E402
from src.real_data import DATASETS, load_objective, read_scores, sha256  # noqa: E402

_CACHE: dict = {}
SKIPPED: list[str] = []


def have_data(key: str = "ampc_10k") -> bool:
    return DATASETS[key].path.exists()


def real(key: str = "ampc_10k", n: int = 1500):
    if (key, n) not in _CACHE:
        _CACHE[(key, n)] = load_objective(key, n_compounds=n)
    return _CACHE[(key, n)]


# -- the metric is conservative -------------------------------------------

def test_tie_aware_recall_is_identical_without_ties():
    """The test that protects every number already published.

    On a continuous landscape the set of compounds clearing the k-th best value
    *is* the top k, so the two metrics must agree exactly. If they ever drift,
    the synthetic results in the README silently change meaning.
    """
    obj = VirtualScreeningObjective("cdk2", n_decoys=1200)
    v = np.asarray(obj.true_values, dtype=float)
    rng = np.random.default_rng(0)
    for k in (10, 25, 50):
        target = true_top_k(v, k)
        for _ in range(12):
            picked = [int(i) for i in rng.choice(len(v), k, replace=False)]
            a, b = recall_at(picked, target), recall_at_tie_aware(picked, v, k)
            assert abs(a - b) < 1e-12, f"k={k}: {a} != {b} on a landscape with no ties"


def test_tie_aware_recall_credits_an_equally_good_compound():
    """Constructed so the answer is known by hand."""
    v = np.array([9.0, 9.0, 9.0, 9.0, 5.0, 4.0], dtype=float)
    # true_top_k(v, 2) names two of the four nines, arbitrarily.
    named = set(int(i) for i in true_top_k(v, 2))
    other = [i for i in range(4) if i not in named]
    assert other, "expected at least one nine outside the named top-2"
    # Picking a nine the argsort did not name scores 0 under the old metric...
    assert recall_at([other[0]], true_top_k(v, 2)) == 0.0
    # ...and correctly counts under the new one.
    assert recall_at_tie_aware([other[0]], v, 2) == 0.5
    # A perfect shortlist still reaches 1.0.
    assert recall_at_tie_aware([0, 1], v, 2) == 1.0


def test_tie_aware_recall_does_not_credit_a_worse_compound():
    v = np.array([9.0, 9.0, 5.0, 4.0], dtype=float)
    assert recall_at_tie_aware([2, 3], v, 2) == 0.0
    assert recall_at_tie_aware([0, 2], v, 2) == 0.5


def test_cutoff_is_the_kth_best_value():
    v = np.array([1.0, 5.0, 3.0, 9.0, 7.0], dtype=float)
    assert top_k_cutoff(v, 1) == 9.0
    assert top_k_cutoff(v, 3) == 5.0
    assert top_k_cutoff(v, 99) == 1.0, "k beyond the library should clamp, not crash"


def test_ambiguity_report_flags_a_tied_boundary():
    clean = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    assert tie_ambiguity(clean, 2)["ambiguous"] is False
    tied = np.array([9.0, 9.0, 9.0, 9.0, 1.0])
    report = tie_ambiguity(tied, 2)
    assert report["ambiguous"] is True
    assert report["excluded_by_tie_break"] == 2


# -- the data arrives unaltered -------------------------------------------

def test_real_scores_parse_to_the_published_count():
    if not have_data():
        SKIPPED.append("test_real_scores_parse_to_the_published_count")
        return
    ds = DATASETS["ampc_10k"]
    smiles, scores = read_scores(ds.path)
    assert len(smiles) == len(scores)
    assert len(smiles) == ds.n_compounds, (
        f"parsed {len(smiles)} rows, dataset declares {ds.n_compounds}")
    assert all(s.strip() for s in smiles[:200]), "blank SMILES in the first 200 rows"


def test_real_scores_look_like_docking_output():
    """Vina scores: negative kcal/mol, quantised to 0.1."""
    if not have_data():
        SKIPPED.append("test_real_scores_look_like_docking_output")
        return
    _, scores = read_scores(DATASETS["ampc_10k"].path)
    assert scores.max() < 0, f"expected all-negative Vina scores, max was {scores.max()}"
    assert scores.min() > -20, f"implausible minimum {scores.min()}"
    residual = np.abs(scores * 10 - np.round(scores * 10))
    assert residual.max() < 1e-6, "scores are not quantised to 0.1 kcal/mol"


def test_loading_flips_so_higher_is_better():
    if not have_data():
        SKIPPED.append("test_loading_flips_so_higher_is_better")
        return
    obj = real()
    v = np.asarray(obj.true_values, dtype=float)
    assert v.min() > 0, "values were not flipped; the whole framework assumes higher=better"
    _, raw = read_scores(DATASETS["ampc_10k"].path)
    assert abs(v.max() - (-raw.min())) < 1e-9, "the best compound did not survive the flip"


def test_subsampling_preserves_the_top_of_the_distribution():
    """A uniform sample of a docking library is mostly mediocre compounds.

    Stratifying by score keeps the tail, which is the only part any metric here
    is about. If the best compound can be dropped, 'the true top 50' means
    something different in every run.
    """
    if not have_data():
        SKIPPED.append("test_subsampling_preserves_the_top_of_the_distribution")
        return
    _, raw = read_scores(DATASETS["ampc_10k"].path)
    full_best = float(-raw.min())
    for n in (800, 3000):
        v = np.asarray(real(n=n).true_values, dtype=float)
        assert abs(v.max() - full_best) < 1e-9, (
            f"subsampling to {n} lost the best compound ({v.max()} vs {full_best})")


def test_provenance_travels_with_the_objective():
    if not have_data():
        SKIPPED.append("test_provenance_travels_with_the_objective")
        return
    obj = real()
    prov = getattr(obj, "provenance", None)
    assert prov, "the objective carries no provenance"
    for field in ("citation", "method", "target", "units"):
        assert prov.get(field), f"provenance is missing {field}"
    assert "Vina" in prov["method"]


def test_dataset_checksums_are_stable():
    """Two loads of the same file must give the same landscape."""
    if not have_data():
        SKIPPED.append("test_dataset_checksums_are_stable")
        return
    first = sha256(DATASETS["ampc_10k"].path)
    second = sha256(DATASETS["ampc_10k"].path)
    assert first == second
    a = np.asarray(load_objective("ampc_10k", n_compounds=600).true_values)
    b = np.asarray(load_objective("ampc_10k", n_compounds=600).true_values)
    assert np.array_equal(a, b), "two loads produced different landscapes"


def test_the_real_landscape_is_genuinely_tied_and_the_synthetic_one_is_not():
    """The fact that motivated the metric change, asserted rather than assumed."""
    if not have_data():
        SKIPPED.append("test_the_real_landscape_is_genuinely_tied_and_the_synthetic_one_is_not")
        return
    rv = np.asarray(real(n=3000).true_values, dtype=float)
    sv = np.asarray(VirtualScreeningObjective("cdk2", n_decoys=3000).true_values, dtype=float)
    assert tie_ambiguity(rv, 10)["ambiguous"], (
        "the real landscape shows no tie ambiguity -- the metric change needs a reason")
    assert not tie_ambiguity(sv, 10)["ambiguous"], (
        "the synthetic landscape is tied too; the two metrics may not be equivalent there")


def test_a_campaign_runs_on_the_real_objective():
    if not have_data():
        SKIPPED.append("test_a_campaign_runs_on_the_real_objective")
        return
    from src.screening_campaign import run_screening_campaign
    res = run_screening_campaign(objective=real(n=800), planner="always_docking",
                                 budget=80.0, n_rounds=6, top_k=25, seed=0, verbose=False)
    assert res.metrics["cost_spent"] <= 80.0 + 1e-9
    assert 0.0 <= res.metrics["recall_at_k"] <= 1.0


def _run_all() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            mark = "skip" if fn.__name__ in SKIPPED else "ok  "
            print(f"{mark} {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    n_skip = len(set(SKIPPED))
    print(f"\n{len(tests) - failed - n_skip}/{len(tests) - n_skip} real-data tests passed"
          + (f" ({n_skip} skipped: dataset not cached)" if n_skip else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())

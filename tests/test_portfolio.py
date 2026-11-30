#!/usr/bin/env python3
"""Tests for target-level budget allocation.

The properties that matter here are the ones a fixed-budget comparison rests
on. If the portfolio can overspend, every allocator comparison is meaningless,
because the winner might simply have spent more. If an allocator can see the
truth, the experiment is rigged. If a target that exhausts its library can be
chosen forever, the campaign stalls without spending anything and the result is
whatever happened before the stall.

There is also a trap this module inherits: a bandit over targets rewarded on
raw improvement per unit cost will pour the budget into whichever target has the
cheapest library, exactly as the evaluator bandit once poured it into a rung
that could not confirm anything. That is tested for directly.

Run: python tests/test_portfolio.py   (or pytest -q)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.objectives.screening import VirtualScreeningObjective  # noqa: E402
from src.portfolio import (  # noqa: E402
    ALLOCATORS,
    BanditTargetAllocator,
    PortfolioState,
    TargetPrior,
    make_allocator,
    make_priors,
    run_portfolio_campaign,
)

_CACHE: dict = {}
NAMES = ["egfr#0", "cdk2#0", "cmet#0", "egfr#1"]


def objectives(names=None) -> dict:
    names = list(names) if names else NAMES
    for n in names:
        if n not in _CACHE:
            _CACHE[n] = VirtualScreeningObjective(n, n_decoys=350)
    return {n: _CACHE[n] for n in names}


def yields(objs: dict, top_k: int = 25) -> dict:
    return {n: float(np.sort(np.asarray(o.true_values))[-top_k:].mean())
            for n, o in objs.items()}


def run(allocator: str, budget: float = 320.0, seed: int = 0,
        correlation: float = 0.5, names=None, **kw):
    objs = objectives(names)
    pri = make_priors(list(objs), yields(objs), correlation=correlation, seed=seed)
    return run_portfolio_campaign(objectives=dict(objs), priors=pri,
                                  allocator=allocator, budget=budget,
                                  batch_size=16, top_k=25, seed=seed, **kw)


# -- the budget ------------------------------------------------------------

def test_no_allocator_can_overspend():
    """Every fixed-budget comparison in the report depends on this."""
    for allocator in sorted(ALLOCATORS):
        for budget in (160.0, 320.0):
            res = run(allocator, budget=budget)
            assert res.metrics["cost_spent"] <= budget + 1e-9, (
                f"{allocator} spent {res.metrics['cost_spent']:.2f} of {budget:g}")


def test_per_target_costs_sum_to_the_total():
    res = run("bandit_target")
    total = sum(v["cost"] for v in res.per_target.values())
    assert abs(total - res.metrics["cost_spent"]) < 1e-6, (
        f"per-target costs sum to {total:.4f}, ledger says {res.metrics['cost_spent']:.4f}")


def test_the_allocation_log_accounts_for_every_unit_spent():
    res = run("uniform")
    logged = sum(row["cost"] for row in res.allocation_log)
    assert abs(logged - res.metrics["cost_spent"]) < 1e-6, (
        "the allocation log does not reconstruct the spend")


# -- the allocators behave as named ---------------------------------------

def test_uniform_spreads_across_every_target():
    res = run("uniform", budget=320.0)
    rounds = [v["rounds"] for v in res.per_target.values()]
    assert min(rounds) > 0, "a target was never touched by the uniform allocator"
    assert max(rounds) - min(rounds) <= 1, f"uniform was not uniform: {rounds}"


def test_greedy_prior_concentrates_on_its_favourite():
    objs = objectives()
    pri = make_priors(list(objs), yields(objs), correlation=0.9, seed=0)
    favourite = max(pri, key=lambda t: pri[t].score)
    res = run_portfolio_campaign(objectives=dict(objs), priors=pri,
                                 allocator="greedy_prior", budget=320.0,
                                 batch_size=16, top_k=25, seed=0)
    spend = res.per_target[favourite]["cost"]
    assert spend >= 0.9 * res.metrics["cost_spent"], (
        f"greedy_prior spread its budget instead of concentrating ({spend:.1f} "
        f"of {res.metrics['cost_spent']:.1f} on its top-ranked target)")


def test_bandit_probes_every_target_before_committing():
    res = run("bandit_target", budget=480.0)
    touched = [v["rounds"] for v in res.per_target.values()]
    assert min(touched) > 0, (
        f"the bandit committed before probing every arm: {touched}")


def test_hit_seeking_moves_on_after_a_hit():
    res = run("hit_seeking", budget=480.0)
    assert res.metrics["targets_touched"] == res.metrics["n_targets"], (
        "hit_seeking left a target unprobed")


# -- the trap --------------------------------------------------------------

def test_bandit_reward_is_progress_per_cost_not_raw_improvement():
    """The failure the evaluator bandit already fell into, one level up.

    Two arms: one that improves a lot for a lot, one that improves nothing for
    almost nothing. A reward that is not normalised by *confirmed* progress
    lets the second look attractive. This asserts the arm that actually makes
    progress ends up with the higher learned reward.
    """
    alloc = BanditTargetAllocator()
    for _ in range(5):
        alloc.observe("useful", gain=1.0, cost=10.0, hits=2)
        alloc.observe("useless", gain=0.0, cost=0.1, hits=0)
    assert alloc.rewards["useful"] > alloc.rewards["useless"], (
        f"a target that made no progress scored higher: {alloc.rewards}")


def test_an_exhausted_target_is_retired_not_chosen_forever():
    """A tiny library runs out; the portfolio must move on and still spend."""
    objs = {"egfr#0": VirtualScreeningObjective("egfr#0", n_decoys=40),
            "cdk2#0": VirtualScreeningObjective("cdk2#0", n_decoys=600)}
    pri = make_priors(list(objs), yields(objs), correlation=0.0, seed=0)
    res = run_portfolio_campaign(objectives=dict(objs), priors=pri,
                                 allocator="uniform", budget=400.0,
                                 batch_size=16, top_k=20, seed=0)
    assert set(res.per_target) == {"egfr#0", "cdk2#0"}, (
        "a retired target vanished from the report")
    assert res.metrics["cost_spent"] > 200.0, (
        f"the portfolio stalled on an exhausted target (spent only "
        f"{res.metrics['cost_spent']:.1f} of 400)")


def test_allocators_see_no_ground_truth():
    """A PortfolioState must carry only what a real allocator could know."""
    seen: list[PortfolioState] = []

    class Spy:
        name = "spy"

        def choose(self, s):
            seen.append(s)
            return min(s.rounds_by_target, key=lambda t: (s.rounds_by_target[t], t))

        def observe(self, *a, **k):
            pass

    objs = objectives()
    pri = make_priors(list(objs), yields(objs), correlation=0.5, seed=0)
    run_portfolio_campaign(objectives=dict(objs), priors=pri, allocator=Spy(),
                           budget=160.0, batch_size=16, top_k=25, seed=0)
    assert seen, "the allocator was never consulted"
    fields = set(vars(seen[0]))
    forbidden = {"true_values", "objectives", "slots", "target_set", "yields"}
    assert not (fields & forbidden), f"ground truth leaked into the allocator: {fields & forbidden}"


# -- determinism -----------------------------------------------------------

def test_portfolio_is_deterministic_for_a_fixed_seed():
    a = run("bandit_target", seed=3)
    b = run("bandit_target", seed=3)
    assert a.metrics == b.metrics, "two runs at the same seed disagreed"
    assert a.allocation_log == b.allocation_log, "the allocation sequence was not reproducible"


def test_different_seeds_actually_differ():
    a = run("bandit_target", seed=1)
    b = run("bandit_target", seed=2)
    assert a.allocation_log != b.allocation_log, "the seed had no effect"


# -- priors ----------------------------------------------------------------

def test_prior_correlation_is_what_it_says():
    objs = objectives()
    y = yields(objs)
    names = list(objs)
    for corr in (0.0, 0.9):
        measured = []
        for seed in range(40):
            pri = make_priors(names, y, correlation=corr, seed=seed)
            truth = np.array([y[n] for n in names])
            scores = np.array([pri[n].score for n in names])
            if scores.std() > 0 and truth.std() > 0:
                measured.append(float(np.corrcoef(truth, scores)[0, 1]))
        got = float(np.mean(measured))
        assert abs(got - corr) < 0.3, (
            f"requested prior correlation {corr}, measured {got:.2f}")


def test_priors_are_labelled_synthetic():
    p = TargetPrior("x", 0.5, 0.5, 0.5)
    assert p.is_synthetic, "a generated prior was not labelled as synthetic"
    assert p.as_dict()["is_synthetic"] is True


def test_priors_can_be_loaded_from_a_table():
    """The seam a real nomination pipeline plugs into."""
    import tempfile

    from src.portfolio import priors_from_table

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write("target,cell_type_specificity,tractability,n_known_ligands_scaled\n")
        fh.write("egfr#0,0.9,0.8,0.7\ncdk2#0,0.3,0.4,0.2\n")
        path = fh.name
    pri = priors_from_table(path, columns={
        "expression_specificity": "cell_type_specificity",
        "druggability": "tractability",
        "known_ligand_density": "n_known_ligands_scaled"})
    assert set(pri) == {"egfr#0", "cdk2#0"}
    assert pri["egfr#0"].score > pri["cdk2#0"].score
    assert all(not p.is_synthetic for p in pri.values()), (
        "loaded priors must not be labelled synthetic -- that label is the only thing "
        "distinguishing a real nomination from a generated one")


def test_loaded_priors_refuse_bad_input_instead_of_coping():
    """A missing piece of evidence is not a zero, and 5 is not a probability."""
    import tempfile

    from src.portfolio import priors_from_table

    for body, why in [
        ("target,expression_specificity,druggability,known_ligand_density\na,5,0.5,0.5\n",
         "out-of-range value"),
        ("target,expression_specificity,druggability,known_ligand_density\na,,0.5,0.5\n",
         "missing value"),
    ]:
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
            fh.write(body)
            path = fh.name
        try:
            priors_from_table(path)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted a table with a {why}")


def test_loaded_priors_drive_the_allocators_unchanged():
    """The allocators must not know or care where a prior came from."""
    import tempfile

    from src.portfolio import priors_from_table

    objs = objectives(["egfr#0", "cdk2#0", "cmet#0"])
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write("target,expression_specificity,druggability,known_ligand_density\n")
        for i, name in enumerate(objs):
            v = 0.9 - 0.3 * i
            fh.write(f"{name},{v},{v},{v}\n")
        path = fh.name
    pri = priors_from_table(path)
    res = run_portfolio_campaign(objectives=dict(objs), priors=pri,
                                 allocator="greedy_prior", budget=240.0,
                                 batch_size=16, top_k=25, seed=0)
    assert res.metrics["cost_spent"] <= 240.0 + 1e-9
    assert res.priors["egfr#0"]["is_synthetic"] is False, (
        "the report lost track of whether its priors were real")


def test_unknown_allocator_is_refused():
    try:
        make_allocator("hopeful")
    except ValueError as exc:
        assert "hopeful" in str(exc)
    else:
        raise AssertionError("an unknown allocator was accepted")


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
    print(f"\n{len(tests) - failed}/{len(tests)} portfolio tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())

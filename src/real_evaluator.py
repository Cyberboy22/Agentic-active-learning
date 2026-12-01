"""A campaign that measures by docking, not by adding noise.

This is the seam the whole project has been claiming and not demonstrating.
Every planner, acquisition function, surrogate, cost ledger and provenance
record in this repository was written against one narrow interface. If that
interface can be backed by a real docking engine without changing anything
above it, then the orchestration layer really is domain-agnostic -- which is
the claim, and until now it was only ever tested against a noise model.

What is real here and what is not
---------------------------------
**Real:** the coordinates, the pocket, the conformers, the pose search, the two
published scoring functions, and the cost -- which is measured in seconds
rather than declared. Every number a campaign sees comes from
`engine.dock(smiles)`.

**A modelling choice:** `true_values`. A real objective still needs a notion of
"the right answer" for recall to mean anything, and there is no experimental
affinity for these compounds here. The truth is taken to be the best score any
available method gives a compound. That is a defensible convention -- it is
what a consensus-scoring pipeline would do -- and it is a convention, not a
measurement. It also means recall measures *agreement with the best available
method*, not agreement with reality. Anything built on it should say so.

Caching
-------
Docking is deterministic for a fixed seed and costs seconds. An active-learning
loop revisits compounds constantly. Without a cache a campaign would pay
repeatedly for an answer it already has, and the cost ledger -- which every
result in this repository is measured against -- would be fiction. So each
(compound, method) pair is docked exactly once and the measured wall-clock time
is recorded the first time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .docking import SCORING_FUNCTIONS, DockingEngine, Receptor
from .evaluators import Evaluator
from .pool import build_pool


@dataclass
class RealDockingObjective:
    """A pool objective whose values come from a docking engine."""

    smiles: list[str]
    receptor_pdb: str | Path
    ligand_sdf: str | Path
    n_conformers: int = 3
    n_starts: int = 8
    seed: int = 0
    scoring_functions: tuple[str, ...] = tuple(sorted(SCORING_FUNCTIONS))

    pool: object = field(init=False)
    name: str = field(init=False, default="real_docking")
    _engines: dict = field(init=False, default_factory=dict)
    _cache: dict = field(init=False, default_factory=dict)
    _seconds: dict = field(init=False, default_factory=dict)
    _truth: np.ndarray | None = field(init=False, default=None)
    n_dockings: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.pool = build_pool(list(self.smiles))
        # build_pool may canonicalise or drop entries; follow it so indices line up.
        self.smiles = list(self.pool.smiles)
        receptor = Receptor.from_pdb(self.receptor_pdb)
        for name in self.scoring_functions:
            self._engines[name] = DockingEngine.around_ligand(
                receptor, self.ligand_sdf, scoring=name, box_padding=6.0)
            self._seconds[self._rung(name)] = 0.0

    # -- naming ------------------------------------------------------------

    @staticmethod
    def _rung(scoring: str) -> str:
        return f"docking_{scoring}"

    @staticmethod
    def _scoring(rung: str) -> str:
        return rung.removeprefix("docking_")

    # -- measurement -------------------------------------------------------

    def dock_score(self, index: int, rung: str) -> float:
        """Dock one compound with one method. Cached; higher is better."""
        key = (int(index), rung)
        if key in self._cache:
            return self._cache[key]
        scoring = self._scoring(rung)
        if scoring not in self._engines:
            raise ValueError(f"no engine for {rung!r}; have {sorted(self._engines)}")
        t0 = time.time()
        result = self._engines[scoring].dock(
            self.smiles[int(index)], n_conformers=self.n_conformers,
            n_starts=self.n_starts, seed=self.seed)
        self._seconds[rung] += time.time() - t0
        self.n_dockings += 1
        # Docking returns an energy, lower is better. Flip, as everywhere else.
        value = -float(result.score) if np.isfinite(result.score) else float("-inf")
        self._cache[key] = value
        return value

    def measured_seconds(self, rung: str) -> float:
        return self._seconds.get(rung, 0.0)

    # -- the objective interface ------------------------------------------

    @property
    def true_values(self) -> np.ndarray:
        """Best score across available methods. A convention, not a measurement.

        Computed once, by docking every compound with every method -- which is
        the expensive thing a campaign is supposed to avoid, and is exactly why
        it can only be done on a pool this small. It is the answer key, not
        something a campaign is allowed to see.
        """
        if self._truth is None:
            vals = []
            for i in range(len(self.smiles)):
                best = max(self.dock_score(i, self._rung(s))
                           for s in self.scoring_functions)
                vals.append(best)
            self._truth = np.asarray(vals, dtype=float)
        return self._truth

    def true_top_k(self, k: int) -> np.ndarray:
        return np.argsort(self.true_values)[::-1][:k]

    def smiles_at(self, index: int) -> str:
        return self.smiles[int(index)]

    def __len__(self) -> int:
        return len(self.smiles)


class _RealEvaluator(Evaluator):
    """An evaluator that docks instead of adding noise.

    Subclasses `Evaluator` so the oracle, ledger, planners and provenance need
    no special case. `measure` ignores the true value it is handed and the
    random generator entirely -- there is nothing to simulate.
    """

    def __init__(self, name: str, objective: RealDockingObjective, cost: float,
                 description: str, fidelity: float = 0.8):
        # `fidelity` is not a property of the instrument here, it is how well
        # this method agrees with the truth convention (the best score across
        # methods). It is what the surrogate weights training points by and
        # what the posterior shortlist shrinks toward, so leaving it at 1.0
        # would tell the rest of the framework that a single scoring function
        # is ground truth. `calibrate_ladder` measures it instead.
        super().__init__(name=name, cost=cost, fidelity=fidelity,
                         description=description, confirms=True)
        object.__setattr__(self, "_objective", objective)

    def measure_index(self, index: int) -> float:
        return self._objective.dock_score(index, self.name)


def docking_ladder(objective: RealDockingObjective,
                   seconds_per_run: float | None = None) -> list[Evaluator]:
    """The evaluator ladder for a real-docking campaign.

    Cost is in seconds of compute, timed rather than assumed. On the first
    call nothing has been docked yet, so a nominal cost is used until the
    engine has been exercised; `calibrate_ladder` replaces it with measurement.
    """
    out = []
    for scoring in objective.scoring_functions:
        rung = objective._rung(scoring)
        measured = objective.measured_seconds(rung)
        n = max(1, objective.n_dockings)
        cost = seconds_per_run or (measured / n if measured else 1.0)
        out.append(_RealEvaluator(
            rung, objective, cost=max(cost, 1e-6),
            description=(f"{scoring} scoring over real conformers in the pocket "
                         f"({SCORING_FUNCTIONS[scoring]['source']})")))
    return out


def calibrate_ladder(objective: RealDockingObjective, n_probe: int = 5
                     ) -> list[Evaluator]:
    """Time each method on a few compounds, then price the ladder by measurement.

    The cost ladder in `cost_models.py` was invented, then recalibrated from
    published throughput figures. Here there is no need for either: the engine
    is right there, so it is timed.
    """
    probe = list(range(min(n_probe, len(objective))))
    costs = {}
    for scoring in objective.scoring_functions:
        rung = objective._rung(scoring)
        t0 = time.time()
        for i in probe:
            objective.dock_score(i, rung)
        costs[rung] = max((time.time() - t0) / max(len(probe), 1), 1e-6)

    # Fidelity, measured rather than assumed: how well each method's ranking
    # agrees with the truth convention over the probe set.
    truth = np.asarray(objective.true_values, dtype=float)
    out = []
    for scoring in objective.scoring_functions:
        rung = objective._rung(scoring)
        mine = np.array([objective.dock_score(i, rung) for i in range(len(objective))])
        if mine.std() > 1e-12 and truth.std() > 1e-12:
            rho = float(np.clip(np.corrcoef(mine, truth)[0, 1], 0.05, 0.999))
        else:
            rho = 0.8
        out.append(_RealEvaluator(
            rung, objective, cost=costs[rung], fidelity=rho,
            description=(f"{scoring} scoring over real conformers, "
                         f"{costs[rung]:.2f} s/compound, agreement with the truth "
                         f"convention {rho:.2f} (measured)")))
    return out

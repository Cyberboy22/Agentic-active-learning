"""Which *target* should the next slice of compute go to?

Everything else in this repository answers a question inside one screening
campaign: which compound next, measured with which method. This module asks the
question one level up, and it is the question a lab actually faces first.

Why this layer has to exist
---------------------------
Target-discovery pipelines do not nominate one protein. The Hayat lab's
NephroAIX knowledge graph -- 2.1 million associations over 170k nodes, with
single-cell transcriptomics from ~300k cells projected onto it -- reports
roughly 1,900 disease-associated sub-networks and the targets implicated by
them. Nobody can dock a library against 1,900 targets. Something has to choose,
and today that choice is made by hand, once, before any screening evidence
exists.

But screening evidence arrives continuously. Three rounds into a campaign you
know something you did not know when you picked the target: whether anything is
there. A target whose early rounds find nothing has told you something, and a
budget that cannot respond to it is spending compute on a question that has
already been answered.

So: arms are targets, the reward is confirmed progress per unit cost, and the
allocator may move the remaining budget when a target stops paying out.

What is deliberately held fixed
-------------------------------
Within-target planning is **identical across every allocator**: the same
surrogate, the same acquisition function, the same evaluator. Only the
allocation differs. That is the whole design: if adaptive allocation wins, it
cannot be because it also happened to plan better inside a target.

This is a simplified round compared with `screening_campaign.py` -- no reviewer
channel, no method selection, no analogue search. That is not an oversight. The
full loop has its own experiments; mixing both decisions into one comparison
would make a win unattributable.

The prior, and why it is deliberately imperfect
-----------------------------------------------
Each target carries a prior score standing in for what is known before any
compound is docked: how specifically the target is expressed in the diseased
cell type, how druggable its pocket looks, how many known ligands exist. In a
real deployment this comes from the knowledge graph. Here it is generated with
a **stated correlation** to the target's true yield, because that correlation is
the entire experiment:

* at correlation 1.0 the prior is an oracle and `greedy_prior` must win -- any
  adaptive allocator that beats it is cheating or broken;
* at correlation 0.0 the prior is noise and only in-campaign evidence can help;
* in between is where a real nomination pipeline sits, and where the question
  is live.

Reporting a win without sweeping that parameter would be reporting a property of
one arbitrary setting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .acquisition import score as acq_score
from .cost_models import ladder_for
from .diversity import greedy_maxmin
from .evaluators import MultiFidelityOracle
from .metrics import true_top_k
from .surrogate import make_surrogate


@dataclass
class TargetPrior:
    """What is believed about a target before a single compound is docked.

    The fields are named for what they would be in a real pipeline. In this
    simulator they are generated, and `is_synthetic` says so -- nothing here is
    a claim about any protein.
    """

    target: str
    expression_specificity: float
    druggability: float
    known_ligand_density: float
    is_synthetic: bool = True

    @property
    def score(self) -> float:
        """One number for allocators that want a single prior."""
        return float(np.clip(
            0.4 * self.expression_specificity
            + 0.4 * self.druggability
            + 0.2 * self.known_ligand_density,
            0.0, 1.0))

    def as_dict(self) -> dict:
        return {"target": self.target,
                "expression_specificity": round(self.expression_specificity, 4),
                "druggability": round(self.druggability, 4),
                "known_ligand_density": round(self.known_ligand_density, 4),
                "score": round(self.score, 4), "is_synthetic": self.is_synthetic}


def make_priors(targets: list[str], true_yields: dict[str, float],
                correlation: float = 0.5, seed: int = 0) -> dict[str, TargetPrior]:
    """Priors correlated with the truth at a stated strength.

    Generated the same way the evaluator ladder generates a measurement: a
    standardised signal mixed with independent noise so that the correlation
    between the prior and the truth is exactly `correlation`. Using the same
    construction twice is deliberate -- a nomination pipeline *is* a
    low-fidelity measurement of whether a target is worth screening, and
    treating it as one keeps the simulator honest about what it is modelling.
    """
    rng = np.random.default_rng(seed)
    names = list(targets)
    y = np.array([true_yields[t] for t in names], dtype=float)
    z = (y - y.mean()) / (y.std() or 1.0)
    rho = float(np.clip(correlation, 0.0, 1.0))
    signal = rho * z + math.sqrt(max(1.0 - rho * rho, 0.0)) * rng.normal(size=len(names))
    # Squash to [0, 1] without destroying the ordering.
    lo, hi = signal.min(), signal.max()
    scaled = (signal - lo) / ((hi - lo) or 1.0)

    out = {}
    for name, s in zip(names, scaled):
        jitter = rng.uniform(-0.08, 0.08, size=3)
        out[name] = TargetPrior(
            target=name,
            expression_specificity=float(np.clip(s + jitter[0], 0.0, 1.0)),
            druggability=float(np.clip(s + jitter[1], 0.0, 1.0)),
            known_ligand_density=float(np.clip(s + jitter[2], 0.0, 1.0)),
        )
    return out


def priors_from_table(csv_path: str, *, target_column: str = "target",
                      columns: dict[str, str] | None = None
                      ) -> dict[str, TargetPrior]:
    """Load target evidence from a file instead of generating it.

    This is the seam a real nomination pipeline plugs into. The allocators do
    not change and do not know the difference: they read `TargetPrior.score`
    either way.

    The file is one row per target with whatever evidence the pipeline
    produces. Column names are mapped rather than fixed, because every
    knowledge graph names these differently -- NephroAIX-style output might
    call them `cell_type_specificity` and `tractability`, Open Targets calls
    its combined figure `overallAssociationScore`:

        priors_from_table("targets.csv", columns={
            "expression_specificity": "cell_type_specificity",
            "druggability": "tractability",
            "known_ligand_density": "n_known_ligands_scaled",
        })

    Values are expected on [0, 1] and are clipped there, with a warning path
    rather than silent rescaling: a column arriving on the wrong scale is a
    mistake worth noticing, not one to paper over.

    Loaded priors are marked `is_synthetic=False`, which is the only thing in
    this module that distinguishes a real nomination from a generated one. Any
    report built from them says so.
    """
    import csv as _csv

    mapping = {"expression_specificity": "expression_specificity",
               "druggability": "druggability",
               "known_ligand_density": "known_ligand_density"}
    mapping.update(columns or {})

    out: dict[str, TargetPrior] = {}
    with open(csv_path, newline="") as fh:
        for row in _csv.DictReader(fh):
            name = row[target_column].strip()
            if not name:
                continue
            vals = {}
            for field, column in mapping.items():
                raw = row.get(column)
                if raw is None or raw == "":
                    raise ValueError(
                        f"{csv_path}: target {name!r} has no value for {column!r}. "
                        f"A missing piece of evidence is not a zero -- supply it or "
                        f"drop the target.")
                v = float(raw)
                if not (-0.001 <= v <= 1.001):
                    raise ValueError(
                        f"{csv_path}: {column}={v} for {name!r} is outside [0, 1]. "
                        f"Rescale it deliberately rather than letting this be clipped.")
                vals[field] = float(np.clip(v, 0.0, 1.0))
            out[name] = TargetPrior(target=name, is_synthetic=False, **vals)
    if not out:
        raise ValueError(f"no usable rows in {csv_path}")
    return out


# --------------------------------------------------------------------------
# One target's running campaign.
# --------------------------------------------------------------------------


@dataclass
class TargetSlot:
    """A screening campaign on one target, advanced one round at a time."""

    target: str
    objective: object
    oracle: MultiFidelityOracle
    prior: TargetPrior
    top_k: int
    evaluator: str
    rng: np.random.Generator
    target_set: set[int] = field(default_factory=set)
    rounds_run: int = 0
    cost_spent: float = 0.0
    history: list[dict] = field(default_factory=list)

    @property
    def confirmed_hits(self) -> int:
        return len(self.oracle.confirmed_indices() & self.target_set)

    @property
    def recall(self) -> float:
        return self.confirmed_hits / max(len(self.target_set), 1)

    def best_confirmed(self) -> float:
        vals = [o.value for o in self.oracle.observations
                if self.oracle.ladder[o.evaluator].confirms]
        return max(vals) if vals else float("-inf")

    def step(self, batch_size: int, surrogate_kind: str = "random_forest",
             acquisition: str = "ucb", kappa: float = 1.5,
             diversity: float = 0.2) -> dict:
        """One round on this target. Identical for every allocator."""
        ev = self.oracle.ladder[self.evaluator]
        before_best = self.best_confirmed()
        before_cost = self.oracle.ledger.spent

        measured = {o.index for o in self.oracle.observations
                    if o.fidelity >= ev.fidelity - 1e-9}
        available = np.array([i for i in range(len(self.objective.pool))
                              if i not in measured], dtype=int)
        if len(available) == 0:
            return {"target": self.target, "batch": 0, "cost": 0.0, "exhausted": True}

        n_cand = min(800, len(available))
        cand = self.rng.choice(available, size=n_cand, replace=False)

        X, y, w = self.oracle.training_set()
        if len(y) >= 4 and len(np.unique(y)) >= 2:
            model = make_surrogate(surrogate_kind, seed=int(self.rng.integers(1 << 30)))
            model.fit(X, y, weights=w)
            mean, std = model.predict(self.objective.pool.features[cand])
            best = float(np.max(y))
            scores = acq_score(acquisition, mean, std, best=best, kappa=kappa, rng=self.rng)
        else:
            scores = self.rng.normal(size=len(cand))

        k = min(batch_size, len(cand), self.oracle.ledger.affordable_count(ev))
        if k < 1:
            return {"target": self.target, "batch": 0, "cost": 0.0, "exhausted": False}

        local = greedy_maxmin(self.objective.pool.features[cand], scores, k, diversity)
        chosen = [int(cand[i]) for i in local]
        self.oracle.measure_batch(chosen, ev.name, self.rounds_run)

        spent = self.oracle.ledger.spent - before_cost
        self.cost_spent += spent
        self.rounds_run += 1
        after_best = self.best_confirmed()
        gain = (after_best - before_best) if math.isfinite(before_best) else 0.0

        record = {"target": self.target, "round": self.rounds_run, "batch": len(chosen),
                  "cost": round(spent, 4), "confirmed_hits": self.confirmed_hits,
                  "recall": round(self.recall, 4), "gain": round(float(gain), 4),
                  "exhausted": False}
        self.history.append(record)
        return record


# --------------------------------------------------------------------------
# Allocators.
# --------------------------------------------------------------------------


@dataclass
class PortfolioState:
    """What an allocator knows when it decides where the next slice goes."""

    round_idx: int
    budget_total: float
    budget_spent: float
    priors: dict[str, float]
    cost_by_target: dict[str, float]
    rounds_by_target: dict[str, int]
    confirmed_hits_by_target: dict[str, int]
    best_gain_by_target: dict[str, float]

    @property
    def remaining(self) -> float:
        return max(self.budget_total - self.budget_spent, 0.0)


class UniformAllocator:
    """Split the budget evenly. The floor every other allocator must clear.

    This is not a strawman. Spreading a fixed budget across every nominated
    target is what a careful group does by default, and it is a strong policy
    whenever the per-target yield is similar or the prior is uninformative.
    """

    name = "uniform"

    def choose(self, s: PortfolioState) -> str:
        return min(s.rounds_by_target, key=lambda t: (s.rounds_by_target[t], t))

    def observe(self, target: str, gain: float, cost: float, hits: int) -> None:
        pass


class GreedyPriorAllocator:
    """Spend everything on whichever target the prior likes most.

    What a nomination pipeline does today if its ranking is taken at face value.
    Exactly right when the prior is good and exactly wrong when it is not, which
    is why the prior's correlation with the truth is swept rather than fixed.
    """

    name = "greedy_prior"

    def choose(self, s: PortfolioState) -> str:
        return max(s.priors, key=lambda t: (s.priors[t], t))

    def observe(self, target: str, gain: float, cost: float, hits: int) -> None:
        pass


class BanditTargetAllocator:
    """UCB1 over targets, warm-started from the prior.

    The reward is **confirmed progress per unit cost** -- the same definition
    the evaluator bandit arrived at, and for the same reason. Rewarding any
    improvement per unit cost is won trivially by whatever is cheapest, and at
    the portfolio level the equivalent failure is pouring the budget into
    whichever target happens to have the cheapest library. That trap is already
    documented in `planners.BanditPlanner`; it is restated here because the
    fix has to be re-applied at every level where a bandit is used, and
    forgetting it once is enough.
    """

    name = "bandit_target"

    def __init__(self, c: float = 1.4, prior_weight: float = 0.3):
        self.c = c
        self.prior_weight = prior_weight
        self.counts: dict[str, int] = {}
        self.rewards: dict[str, float] = {}

    def choose(self, s: PortfolioState) -> str:
        unseen = [t for t in s.priors if self.counts.get(t, 0) == 0]
        if unseen:
            # Probe each target once before trusting any comparison between
            # them. A bandit that commits before it has seen an arm is just a
            # greedy rule with extra steps.
            return max(unseen, key=lambda t: (s.priors[t], t))
        total = sum(self.counts.values())
        def ucb(t: str) -> float:
            n = self.counts[t]
            bonus = self.c * math.sqrt(math.log(max(total, 2)) / n)
            return (self.rewards.get(t, 0.0)
                    + self.prior_weight * s.priors[t]
                    + bonus)
        return max(s.priors, key=lambda t: (ucb(t), t))

    def observe(self, target: str, gain: float, cost: float, hits: int) -> None:
        reward = max(gain, 0.0) / max(cost, 1e-9)
        self.counts[target] = self.counts.get(target, 0) + 1
        n = self.counts[target]
        prev = self.rewards.get(target, 0.0)
        self.rewards[target] = prev + (reward - prev) / n


class HitSeekingAllocator:
    """Move on once a target has produced a confirmed hit.

    The portfolio objective is coverage -- *how many* nominated targets yielded
    something worth following up -- not depth on any one. This allocator encodes
    that directly: probe, and when a target pays out, go and probe another. It
    exists because an allocator optimised for the stated objective is a fairer
    comparison than a bandit optimised for something adjacent to it.
    """

    name = "hit_seeking"

    def __init__(self):
        self.satisfied: set[str] = set()

    def choose(self, s: PortfolioState) -> str:
        for t, hits in s.confirmed_hits_by_target.items():
            if hits > 0:
                self.satisfied.add(t)
        hungry = [t for t in s.priors if t not in self.satisfied]
        pool = hungry or list(s.priors)
        return min(pool, key=lambda t: (s.rounds_by_target.get(t, 0), -s.priors[t], t))

    def observe(self, target: str, gain: float, cost: float, hits: int) -> None:
        if hits > 0:
            self.satisfied.add(target)


ALLOCATORS = {
    "uniform": UniformAllocator,
    "greedy_prior": GreedyPriorAllocator,
    "bandit_target": BanditTargetAllocator,
    "hit_seeking": HitSeekingAllocator,
}


def make_allocator(name: str):
    if name not in ALLOCATORS:
        raise ValueError(f"unknown allocator {name!r}; choose from {sorted(ALLOCATORS)}")
    return ALLOCATORS[name]()


# --------------------------------------------------------------------------
# The portfolio campaign.
# --------------------------------------------------------------------------


@dataclass
class PortfolioResult:
    allocator: str
    targets: list[str]
    metrics: dict
    per_target: dict[str, dict]
    allocation_log: list[dict]
    priors: dict[str, dict]

    @property
    def targets_with_a_hit(self) -> int:
        return self.metrics["targets_with_a_hit"]


def run_portfolio_campaign(
    *,
    objectives: dict[str, object],
    priors: dict[str, TargetPrior],
    allocator: str | object = "uniform",
    budget: float = 600.0,
    batch_size: int = 16,
    top_k: int = 25,
    evaluator: str = "docking",
    cost_model: str = "synthetic",
    max_rounds: int = 200,
    seed: int = 0,
    verbose: bool = False,
    log=print,
) -> PortfolioResult:
    """One shared budget, many candidate targets, one allocation decision a round.

    The budget is enforced globally and exactly: a slice is granted only if the
    target can afford a full batch within what is left, so the portfolio can
    never overspend. That is the property a comparison at fixed budget depends
    on, and it is asserted in the tests rather than assumed.
    """
    rng = np.random.default_rng(seed)
    alloc = make_allocator(allocator) if isinstance(allocator, str) else allocator
    alloc_name = getattr(alloc, "name", str(allocator))

    slots: dict[str, TargetSlot] = {}
    for name, obj in objectives.items():
        ladder = ladder_for(name, cost_model)
        # Each slot is given the whole budget as its ceiling; the portfolio,
        # not the slot, is what actually limits spending. Without this a slot
        # would refuse work the portfolio could still afford.
        oracle = MultiFidelityOracle(obj, ladder, budget=budget, seed=seed)
        slots[name] = TargetSlot(
            target=name, objective=obj, oracle=oracle, prior=priors[name],
            top_k=top_k, evaluator=evaluator,
            rng=np.random.default_rng(rng.integers(1 << 30)),
            target_set=set(int(i) for i in true_top_k(obj.true_values, top_k)),
        )

    spent = 0.0
    log_rows: list[dict] = []
    # Slots with nothing left to measure are retired from the menu but kept
    # here, so a target that exhausted its library still appears in the report
    # with everything it found.
    retired: dict[str, TargetSlot] = {}
    unit_cost = slots[next(iter(slots))].oracle.ladder[evaluator].cost

    for r in range(max_rounds):
        slice_cost = unit_cost * batch_size
        if budget - spent < slice_cost - 1e-9:
            break
        state = PortfolioState(
            round_idx=r, budget_total=budget, budget_spent=spent,
            priors={t: s.prior.score for t, s in slots.items()},
            cost_by_target={t: s.cost_spent for t, s in slots.items()},
            rounds_by_target={t: s.rounds_run for t, s in slots.items()},
            confirmed_hits_by_target={t: s.confirmed_hits for t, s in slots.items()},
            best_gain_by_target={t: (s.history[-1]["gain"] if s.history else 0.0)
                                 for t, s in slots.items()},
        )
        choice = alloc.choose(state)
        rec = slots[choice].step(batch_size)
        if rec["batch"] == 0:
            # This target has nothing left to add. Retire it so the allocator
            # cannot spend the rest of the campaign choosing it again -- an
            # allocator that keeps picking an exhausted target would stall the
            # whole portfolio without spending a unit of budget.
            log_rows.append({"round": r, "target": choice, "retired": True,
                             "cost": 0.0, "cumulative_cost": round(spent, 4)})
            retired[choice] = slots.pop(choice)
            if not slots:
                break
            continue

        spent += rec["cost"]
        alloc.observe(choice, rec["gain"], rec["cost"], rec["confirmed_hits"])
        log_rows.append({"round": r, "target": choice, "batch": rec["batch"],
                         "cost": rec["cost"], "cumulative_cost": round(spent, 4),
                         "confirmed_hits": rec["confirmed_hits"],
                         "recall": rec["recall"], "retired": False})
        if verbose:
            log(f"  round {r:3d} -> {choice:10s} n={rec['batch']:3d} "
                f"cost={rec['cost']:7.2f} total={spent:8.2f} "
                f"hits={rec['confirmed_hits']:2d} recall={rec['recall']:.2f}")

    all_slots = {**retired, **slots}

    per_target = {
        t: {"cost": round(s.cost_spent, 4), "rounds": s.rounds_run,
            "confirmed_hits": s.confirmed_hits, "recall": round(s.recall, 4),
            "prior": round(s.prior.score, 4),
            "n_confirmed": len(s.oracle.confirmed_indices())}
        for t, s in all_slots.items()
    }
    hits = [v["confirmed_hits"] for v in per_target.values()]
    recalls = [v["recall"] for v in per_target.values()]
    metrics = {
        "allocator": alloc_name,
        "budget": budget,
        "cost_spent": round(sum(v["cost"] for v in per_target.values()), 4),
        # The portfolio objective: how many nominated targets produced
        # something worth following up. A lab with ten candidate targets and
        # one budget cares about this more than about depth on any one.
        "targets_with_a_hit": sum(1 for h in hits if h > 0),
        "n_targets": len(per_target),
        "total_confirmed_hits": int(sum(hits)),
        "mean_recall": float(np.mean(recalls)) if recalls else 0.0,
        "best_target_recall": float(np.max(recalls)) if recalls else 0.0,
        "targets_touched": sum(1 for v in per_target.values() if v["rounds"] > 0),
    }
    return PortfolioResult(
        allocator=alloc_name, targets=sorted(per_target),
        metrics=metrics, per_target=per_target, allocation_log=log_rows,
        priors={t: s.prior.as_dict() for t, s in all_slots.items()},
    )


"""What the rungs of the ladder actually cost, and how good they actually are.

The ladder in `evaluators.py` was calibrated by hand. Co-folding was priced at
eight docking runs and its accuracy drawn from a uniform range chosen to
straddle docking's. The README has always said plainly that this was the weak
assumption in the whole project:

    "If co-folding is three times the price of docking rather than eight, the
    arithmetic changes completely."

It is not three. Through 2026 the numbers were measured, repeatedly, by people
with no stake in this repository, and they are much further apart than eight:

===================  =========================================================
docking              AdaptiveFlow screens with QuickVina2 on CPU; EXSCALATE
                     reports 2.2k ligands/sec/node on an optimised GPU
                     pipeline. A conventional Vina-class run is seconds of a
                     single core.
co-folding           Boltz-2 affinity prediction: ~77 s/compound (3CLPro) and
                     ~74 s (TNKS2) on one GH200; ~96-100 s/ligand on an RTX
                     4500 Ada, which the same authors restate as roughly
                     1,000 ligands per day on a single GPU.
===================  =========================================================

So the honest ratio is tens of times in wall clock, and a further multiple once
a GPU-hour is priced against a CPU-hour. `GPU_CPU_PRICE_RATIO` is exposed
rather than buried because it is the one number here that a reader may
reasonably disagree with, and the conclusion moves with it.

The part that is not just a bigger number
-----------------------------------------
Re-pricing co-folding upward would only make the existing negative result more
negative. The more interesting thing the 2026 benchmarks show is that
co-folding's accuracy is not randomly distributed across targets. It is
**structured by what you point it at**:

* On congeneric, hit-to-lead-style sets it is strong -- Pearson R around 0.66
  on an FEP+ subset, and competitive with absolute binding free energy
  calculations on the OpenFE set.
* On diverse ultra-large screening hit lists it is weak. The ULVSH benchmark
  (943 compounds from ten ultra-large campaigns, 427 confirmed binders against
  516 confirmed non-binders, all with in vitro assays) is where it struggles.
* Asked which of several targets a ligand prefers, it fails outright.

Classical docking has roughly the opposite shape: usable early enrichment over a
diverse library, poor at ranking close analogues against each other.

That is not a per-target lottery. It is a statement about **which phase of a
campaign each method belongs in** -- and a campaign has phases. Explore broadly
early, refine within a series late. So the ladder here lets a rung's fidelity
depend on how chemically homogeneous the batch being measured is, with
co-folding improving on a focused batch and docking slightly degrading on one.

Honesty about what this is
--------------------------
The costs are measurements, cited above. The *shape* of the fidelity response
is a model of a published pattern, not a measured curve: nobody has published
fidelity-as-a-function-of-batch-homogeneity, and this interpolates between
endpoints that were measured separately on different benchmarks. It is
switchable and off by default (`SYNTHETIC` has zero slope everywhere), so every
number this repository has already reported still reproduces exactly, and any
result that depends on the slope can be identified as depending on it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .evaluators import DEFAULT_LADDER, Evaluator

#: Price of a GPU-hour relative to a CPU-hour. Cloud list prices for an
#: accelerator instance against a general-purpose one sit roughly here, but it
#: is a policy choice as much as a fact -- a group with idle GPUs should set it
#: to 1.0, a group buying time should set it higher. The crossover budget at
#: which co-folding pays for itself moves with it, which is why
#: `cost_sensitivity.py` sweeps it rather than assuming it.
GPU_CPU_PRICE_RATIO = 4.0


@dataclass(frozen=True)
class RungSpec:
    """One rung, with a record of where its numbers came from.

    `source` is the point. A ladder whose costs cannot be traced is a ladder
    whose conclusions cannot be checked, and the previous version's numbers
    were untraceable because they were invented.
    """

    name: str
    cost: float
    fidelity: float
    confirms: bool = False
    #: Width of the per-target uniform range this rung's fidelity is drawn
    #: from. ``None`` pins it to `fidelity` on every target.
    fidelity_range: tuple[float, float] | None = None
    #: Change in fidelity between a maximally diverse batch and a maximally
    #: homogeneous one. Positive: better on a focused series.
    fidelity_slope: float = 0.0
    description: str = ""
    source: str = ""
    measured: str = ""

    def as_dict(self) -> dict:
        return {
            "name": self.name, "cost": self.cost, "fidelity": round(self.fidelity, 4),
            "confirms": self.confirms,
            "fidelity_range": list(self.fidelity_range) if self.fidelity_range else None,
            "fidelity_slope": self.fidelity_slope,
            "source": self.source, "measured": self.measured,
        }


@dataclass(frozen=True)
class CostModel:
    """A named, citable calibration of the evaluator ladder."""

    name: str
    unit: str
    rungs: tuple[RungSpec, ...]
    notes: str = ""
    citations: tuple[str, ...] = field(default_factory=tuple)

    def base_ladder(self) -> list[Evaluator]:
        return [
            Evaluator(r.name, r.cost, r.fidelity, r.description, r.confirms,
                      fidelity_slope=r.fidelity_slope)
            for r in self.rungs
        ]

    def ladder_for_target(self, target: str) -> list[Evaluator]:
        """The ladder as it behaves on one target.

        Per-target variation is kept -- different proteins really are
        differently tractable -- but it is now variation *around* a measured
        centre rather than a range invented to make the question interesting.
        """
        digest = hashlib.sha256(f"fidelity:{self.name}:{target}".encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(digest, "big") % (2**32))
        out = []
        for r in self.rungs:
            value = r.fidelity
            if r.fidelity_range is not None:
                value = float(rng.uniform(*r.fidelity_range))
            out.append(Evaluator(r.name, r.cost, float(np.clip(value, 0.05, 1.0)),
                                 r.description, r.confirms,
                                 fidelity_slope=r.fidelity_slope))
        return out

    def as_dict(self) -> dict:
        return {"name": self.name, "unit": self.unit, "notes": self.notes,
                "citations": list(self.citations),
                "rungs": [r.as_dict() for r in self.rungs]}


# --------------------------------------------------------------------------
# The original hand-calibrated ladder, unchanged.
#
# Kept byte-identical so every result already reported reproduces. It is the
# baseline the literature model is compared against, not a deprecated thing.
# --------------------------------------------------------------------------

SYNTHETIC = CostModel(
    name="synthetic",
    unit="abstract compute units, one docking run = 1.0",
    notes=("Hand-calibrated. Costs and fidelity ranges were chosen to make method "
           "selection a live question, not measured. Every number this repository "
           "reported before the literature model existed used this ladder."),
    rungs=tuple(
        RungSpec(
            name=ev.name, cost=ev.cost, fidelity=ev.fidelity, confirms=ev.confirms,
            fidelity_range=({"docking": (0.55, 0.92), "cofolding": (0.45, 0.97)}
                            .get(ev.name)),
            fidelity_slope=0.0,
            description=ev.description,
            source="invented for this repository",
            measured="nothing -- these are modelling choices",
        )
        for ev in DEFAULT_LADDER
    ),
)


# --------------------------------------------------------------------------
# The literature-calibrated ladder.
# --------------------------------------------------------------------------

#: Seconds of one CPU core for one Vina-class docking run. QuickVina2, which
#: AdaptiveFlow screens with, sits at the fast end of this; conventional
#: AutoDock Vina is slower. The ratio below is what matters, not the absolute.
DOCKING_SECONDS = 5.0

#: Seconds of one GPU for one co-folding affinity prediction. The midpoint of
#: the independently reported 74-100 s/compound range.
COFOLDING_SECONDS = 85.0


def _cofolding_cost(price_ratio: float = GPU_CPU_PRICE_RATIO) -> float:
    """Co-folding's price in docking runs, at a given GPU:CPU price ratio."""
    return (COFOLDING_SECONDS / DOCKING_SECONDS) * price_ratio


def literature_model(price_ratio: float = GPU_CPU_PRICE_RATIO) -> CostModel:
    """The ladder as 2026 measured it, at a stated GPU:CPU price ratio."""
    return CostModel(
        name=f"literature(gpu_cpu={price_ratio:g})",
        unit=f"docking runs; 1.0 = one Vina-class run ~= {DOCKING_SECONDS:g} CPU-seconds",
        notes=(
            "Costs from published 2026 measurements; see per-rung sources. The "
            "fidelity *centres* are taken from reported benchmark performance. The "
            "fidelity *slopes* -- how a method's accuracy changes with the chemical "
            "homogeneity of the batch -- are a model of a published pattern, not a "
            "measured curve, and are the one part of this ladder that is an "
            "interpolation rather than a citation."
        ),
        citations=(
            "Boltz-2 throughput: ~77 s/compound (3CLPro), ~74 s (TNKS2), single GH200 "
            "[Reliability of AI Methods in Drug Discovery, arXiv:2603.05532]",
            "Boltz-2 throughput: ~96-100 s/ligand, ~1000 ligands/day on one GPU "
            "[On the rise of AI technologies in virtual screening, bioRxiv 2026.01.14.699425]",
            "Boltz-2 accuracy, congeneric: Pearson R 0.66 on an FEP+ subset; EF 18.4 at "
            "0.5% on MF-PCBA hit discovery [Boltz-2 reported benchmarks]",
            "Boltz-2 accuracy, diverse hit lists: weak discrimination on ULVSH -- 943 "
            "compounds, 427 confirmed binders vs 516 non-binders, ten ultra-large "
            "campaigns with in vitro assays [bioRxiv 2026.01.14.699425]",
            "Boltz-2 fails to identify the correct target among decoy targets in inverse "
            "virtual screening [ChemRxiv 10.26434/chemrxiv-2025-sf3cs, Jan 2026]",
            "Docking throughput: 2.2k ligands/sec/node [EXSCALATE, arXiv:2110.11644]",
            "Active-learning performance depends on which docking engine generated the "
            "score landscape [Docking-score landscapes shape active-learning performance "
            "across Vina, Glide and SILCS, J Comput Aided Mol Des 2026, "
            "doi:10.1007/s10822-026-00927-x]",
        ),
        rungs=(
            RungSpec(
                name="retrieval", cost=0.002, fidelity=0.45, confirms=False,
                fidelity_range=(0.35, 0.55), fidelity_slope=-0.10,
                description=("Embedding dot product (DrugCLIP-style): pre-encode the library "
                             "once, then one matrix multiply per target. Ranks only, no pose."),
                source="DrugCLIP (Science 2026)",
                measured=("'up to 10 million times faster than docking'; the per-compound "
                          "cost after pre-encoding is a dot product. Degrades within a "
                          "series, where every compound has nearly the same embedding."),
            ),
            RungSpec(
                name="ml_score", cost=0.01, fidelity=0.60, confirms=False,
                fidelity_range=(0.50, 0.72), fidelity_slope=-0.05,
                description=("Learned classifier over fingerprints (PyRMD / Deep Docking "
                             "style): milliseconds per compound once trained."),
                source="PyRMD2Dock (J Chem Inf Model 2026, 66, 8805-8819); AdaptiveFlow",
                measured=("672 classification models screened ~46M compounds; AdaptiveFlow's "
                          "classifier filters 30-70% of compounds before docking."),
            ),
            RungSpec(
                name="docking", cost=1.0, fidelity=0.70, confirms=True,
                fidelity_range=(0.58, 0.82), fidelity_slope=-0.12,
                description=("Classical docking (Vina-class): pose plus score. The cost unit. "
                             "Decent early enrichment over a diverse library, poor at "
                             "separating close analogues."),
                source="EXSCALATE (arXiv:2110.11644); AdaptiveFlow (Nat Biotechnol 2026)",
                measured=("2.2k ligands/sec/node. AdaptiveFlow's FSP1 campaign: 22M docking "
                          "instances, 42 ordered, 33 tested, 2 cleared both bars -- a 6% "
                          "primary hit rate, consistent with a moderate correlation to truth."),
            ),
            RungSpec(
                name="cofolding", cost=round(_cofolding_cost(price_ratio), 2),
                fidelity=0.62, confirms=True,
                fidelity_range=(0.45, 0.78), fidelity_slope=+0.30,
                description=("Co-folding affinity model (Boltz-2 class). Strong within a "
                             "congeneric series, weak on a diverse hit list -- so its value "
                             "depends on what it is pointed at, not only on which target."),
                source="Boltz-2 benchmarks 2026 (see citations)",
                measured=("Pearson R 0.66 on an FEP+ congeneric subset and competitive with "
                          "ABFE on OpenFE; weak discrimination on the diverse ULVSH hit "
                          "lists; fails inverse virtual screening outright. Modelled here as "
                          "a fidelity that rises with batch homogeneity."),
            ),
            RungSpec(
                name="assay", cost=2000.0, fidelity=1.0, confirms=True,
                fidelity_slope=0.0,
                description="Wet-lab measurement: ground truth, weeks of calendar time.",
                source="PyRMD2Dock CD28 campaign (J Chem Inf Model 2026)",
                measured=("150 compounds purchased and tested yielded 12 hits. Priced here "
                          "relative to docking by order of magnitude, not by a published "
                          "per-compound figure -- the number that matters is that it is "
                          "three orders above docking, which it plainly is."),
            ),
        ),
    )


LITERATURE = literature_model()

COST_MODELS: dict[str, CostModel] = {
    "synthetic": SYNTHETIC,
    "literature": LITERATURE,
}


def get_cost_model(name: str, price_ratio: float | None = None) -> CostModel:
    """Look up a cost model by name, optionally re-pricing the GPU rung."""
    if name.startswith("literature"):
        return literature_model(price_ratio if price_ratio is not None
                                else GPU_CPU_PRICE_RATIO)
    if name not in COST_MODELS:
        raise ValueError(f"unknown cost model {name!r}; choose from {sorted(COST_MODELS)}")
    return COST_MODELS[name]


def ladder_for(target: str, cost_model: str | CostModel = "synthetic",
               price_ratio: float | None = None) -> list[Evaluator]:
    """The ladder for one target under a named cost model.

    `synthetic` delegates to the original `evaluators.ladder_for_target`, so it
    is byte-identical to what it has always produced rather than merely
    equivalent-looking. Reproducing old results must not depend on two code
    paths agreeing.
    """
    if isinstance(cost_model, CostModel):
        return cost_model.ladder_for_target(target)
    if cost_model == "synthetic":
        from .evaluators import ladder_for_target
        return ladder_for_target(target, DEFAULT_LADDER)
    return get_cost_model(cost_model, price_ratio).ladder_for_target(target)


def batch_homogeneity(features: np.ndarray, indices) -> float:
    """How chemically alike a batch is, on [0, 1].

    1.0 is k copies of one molecule, 0.0 is maximally spread. Defined as one
    minus the mean pairwise distance, normalised by the distance scale of the
    batch's own feature space, so it does not depend on the featuriser's units.

    This is the quantity a phase-dependent fidelity responds to: an analogue
    series scores high, a diverse exploratory batch scores low.
    """
    idx = list(indices)
    if len(idx) < 2:
        return 1.0
    X = np.asarray(features)[idx]
    diffs = X[:, None, :] - X[None, :, :]
    d = np.sqrt((diffs ** 2).sum(axis=-1))
    iu = np.triu_indices(len(idx), k=1)
    mean_d = float(d[iu].mean())
    # Scale by the spread of the feature space itself: the typical distance
    # between two random library members is ~sqrt(2 * trace(cov)).
    scale = float(np.sqrt(2.0 * np.asarray(features).var(axis=0).sum())) or 1.0
    return float(np.clip(1.0 - mean_d / scale, 0.0, 1.0))

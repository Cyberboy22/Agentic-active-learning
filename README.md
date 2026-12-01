# Agentic Active Learning

**Infrastructure for autonomous scientific campaigns: an agent decides which
expensive experiments to run next, records why, and can prove the result is
reproducible — now including virtual screening, where the agent also decides
*which method* to spend the budget with.**

When every evaluation costs real time or money, the hard question is not *how
do I run an experiment* but *which experiment is worth running next*. In
structure-based drug discovery there is a second question stacked on top of it:
**what should I measure it with?** An embedding model ranks a compound for
almost nothing; docking costs real CPU; a co-folding model costs more again; an
assay costs days. None of those is the right answer everywhere, and something
has to choose.

This repository is a small, readable framework for both decisions.

```
                    ┌──────────────────────────────────────────────┐
 library / design ─▶│  fit surrogate  (mean + uncertainty)         │
                    │  planner decides: strategy AND method   ◀───── campaign state
                    │  propose candidates (global + analogues)     │
                    │  rank, then pick a diverse batch            │
                    │  human checkpoint: approve / veto           │
                    │  spend cost: measure with the chosen method │
                    │  checkpoint                                  │
                    └───────────────────┬──────────────────────────┘
                                        ▼ repeat
                recall · enrichment · cost ledger · decision log · manifest
```

Two campaign types share every component:

| | `run.py` | `run_screening.py` |
|---|---|---|
| design space | continuous box | a fixed library of real molecules |
| budget | count of experiments | **cost**, in compute units |
| oracle | one | a **ladder** of methods at different cost and fidelity |
| "refine near the best" | trust region | analogue search in the catalogue |
| success | gap closed toward the optimum | **recall of the true top-k**, enrichment, cost-to-recall |

---

## Quick start

```bash
pip install -e ".[chem]"          # rdkit comes with the chem extra

python run.py --planner heuristic --objective concrete          # box campaign
python run_screening.py --target egfr --planner cascade         # screening campaign
for t in pipeline screening shortlist cost_models portfolio real_data \
         docking disagreement real_evaluator; do \
    python tests/test_$t.py; done                                # 126 tests
```

Everything runs offline. No API key, no network, no docking engine required.

---

## The screening side

### What is real here, and what is not

This matters more than any result below, so it goes first.

**Real.** The molecules. Actives are published ligand sets for EGFR, CDK2 and
c-Met that ship inside RDKit; the library bulk is the NCI collection. Morgan
fingerprint similarity is computed as it would be in practice. The c-Met set
carries 24 measured free energies, converted with the real thermodynamic
relation and used directly. The protein structure and crystallographic ligand
pose in the 3D viewer are real.

**Not real.** The affinity assigned to every other molecule. There is no docking
engine in this repository, so the objective defines an explicit, documented
affinity model — fingerprint similarity to known actives, plus hydrophobic,
hydrogen-bonding and ligand-efficiency terms, weighted per target. It produces a
landscape with the right *character* for comparing decision rules. **It is not a
prediction about any compound**, and no number out of this repository should be
read as one.

If you have real scores, the adapter is one call:

```python
from src.objectives.screening import from_score_table

objective = from_score_table("dockstring_scores.csv",
                             smiles_column="smiles", value_column="score",
                             higher_is_better=False)   # docking: more negative is better
```

That is the path to running the whole framework on DOCKSTRING's score matrix, a
lab's own Vina output, or in-house assay data. Nothing else changes.

### The evaluator ladder

```python
retrieval   cost 0.002   embedding dot product; ranks only, cannot confirm a hit
ml_score    cost 0.05    learned scoring function
docking     cost 1.0     pose plus score — the unit of cost
cofolding   cost 8.0     co-folding model; excellent on some targets, poor on others
assay       cost 400     ground truth
```

Fidelity is the correlation between what a method reports and the truth, and it
is **per target**. The two structure-based rungs are drawn from overlapping
ranges, independently — so on one target docking is far better than co-folding
and on the next it is the other way round, at eight times the price. That
calibration is the one choice that decides whether method selection is a real
question or a ranking to read off, and it is set to straddle in the spirit of
the co-folding benchmark that reports concordance with experiment ranging from
almost nothing to strong depending on the system.

### Success is recall, not a maximum

The headline metric is **shortlist recall**: hand a chemist the k compounds the
campaign rates highest *on confirmed evidence*, and count how many of the truly
best k are in that list.

This is deliberately harsher than it first appears, and the harshness is the
point. An earlier version counted a compound as found if a confirming evaluator
had merely *touched* it — which quietly rewarded blind measurement and made
evaluator accuracy nearly irrelevant. There is now a test
(`test_recall_requires_recognising_not_merely_measuring`) asserting that
measuring every true hit with a method that cannot recognise them scores zero.

Also reported: enrichment factor at 1% and 5%, BEDROC, coverage recall as a
diagnostic, and **cost to reach a given recall** — the axis the screening
literature reports improvements on.

---

## Does choosing the method per target beat committing to one?

This is the project's central claim, written as an experiment that can fail.

```bash
python experiments/method_selection.py --variants 4 --seeds 6
```

Three real targets is far too small a sample to ask whether a method
generalises, so the experiment also builds deterministic **synthetic landscape
variants** on the same real molecules — different hydrophobic optima, a
different balance between chemotype recognition and physical fit. They are
labelled as synthetic throughout; they say something about how a decision rule
behaves across a range of landscapes, not about chemistry.

### The result: the premise did not reproduce

**12 landscapes × 5 strategies × 6 paired seeds.** Mean recall of the true top-50
at a budget of 240 cost units over a ~1,200-compound library:

| strategy | mean recall |
|---|---:|
| `always_docking` | **0.492** |
| `cascade` | 0.394 |
| `always_cofolding` | 0.071 |
| `bandit` | 0.058 |
| `always_ml_score` | 0.010 |

**The best fixed method was `always_docking` on all twelve landscapes** —
including the seven where co-folding is the *more accurate* model. No adaptive
strategy beat it anywhere; `cascade` came closest and was statistically
indistinguishable on four landscapes and significantly worse on six.

On this benchmark, as built, an orchestration layer is not needed. Committing
to a single mid-cost method beats every alternative tried. That is the opposite
of what the project's premise predicts, and it is reported here rather than
tuned away.

**Why — and what it says about the measurement.** Recall of the true top-k
rewards *coverage*: to hand over 50 compounds you must have measured roughly 50
of them. Co-folding costs eight docking runs, so at a fixed budget it measures
an eighth as many compounds. A method that is more accurate per measurement but
gets eight times fewer of them cannot win a metric built on breadth, however
accurate it is. The cost ratio dominates, and accuracy barely gets a vote.

That is a property of the cost model and the metric as much as of the methods,
so `experiments/cost_sensitivity.py` tests it directly — varying the shortlist
size and the budget on the landscapes where co-folding is clearly the better
model, to find whether there is *any* setting where the expensive rung pays for
itself.

**And at a larger budget, the premise comes back.** On the two landscapes where
co-folding is clearly the better model, varying the budget and the shortlist
size flips the winner:

| landscape | docking fidelity | co-folding fidelity | budget | k | docking | co-folding | winner |
|---|---:|---:|---:|---:|---:|---:|---|
| egfr#1 | 0.61 | 0.96 | 240 | 10 | 0.633 | 0.167 | docking |
| egfr#1 | 0.61 | 0.96 | 240 | 50 | 0.393 | 0.087 | docking |
| egfr#1 | 0.61 | 0.96 | 960 | 10 | 0.367 | **1.000** | co-folding |
| egfr#1 | 0.61 | 0.96 | 960 | 50 | 0.347 | **0.527** | co-folding |
| cdk2#0 | 0.69 | 0.96 | 240 | 10 | 0.300 | **0.333** | co-folding |
| cdk2#0 | 0.69 | 0.96 | 240 | 50 | 0.400 | 0.173 | docking |
| cdk2#0 | 0.69 | 0.96 | 960 | 10 | 0.300 | **0.867** | co-folding |
| cdk2#0 | 0.69 | 0.96 | 960 | 50 | 0.313 | **0.500** | co-folding |

Co-folding wins five of eight settings. The pattern is clean: once the budget
is large enough that the expensive method can measure more compounds than the
shortlist needs, coverage stops being the binding constraint and accuracy
decides — decisively, in one case recovering the entire true top-10.

So the premise does hold. It just does not hold *across targets at a fixed
operating point*; it holds **across operating points**. Which method is right
depends on the budget and on how long a shortlist is wanted, at least as much
as on the target. That is still an argument for something choosing — and it is
a sharper, more testable argument than the one the project started with,
because it names the variables the choice depends on.

**A second finding, which was not what I went looking for.** Docking's recall
*falls* as its budget rises — 0.633 to 0.367 at k=10 on egfr#1, with four times
the compounds measured. More measurement makes it worse. This is selection
bias: with a noisy estimator, every extra compound measured is another chance
for a mediocre one to draw a lucky high reading and displace a genuine hit from
the shortlist. The more you measure with a weak method, the more the top of
your ranking fills with noise.

That has a direct practical reading for a screening campaign: past a point,
buying more cheap measurements actively degrades the shortlist, and the budget
should go to accuracy instead. It also suggests the shortlist should be built
from a model's posterior rather than from raw measurements, which this
framework does not currently do. Reproduce with
`python experiments/cost_sensitivity.py --seeds 3`.

## There is a real docking engine in the loop now

The honest criticism of every version before this one: `evaluators.py` takes a
true value and adds Gaussian noise. That is a *model* of measurement. A reader
opening the code looking for a docking program did not find one, and no amount
of orchestration around a noise model answers a question about docking.

`src/docking.py` is a Python port of the engine in `viewer/dock.js`: a
precomputed energy grid over the pocket, RDKit conformers as rigid bodies,
Monte-Carlo restarts with local refinement, and the published Vina functional
form — two gaussians, repulsion, hydrophobic, hydrogen-bond, over surface
distances.

**It is validated the way a docking engine has to be.** Take imatinib out of
ABL1 (PDB 1iep) and make it find its own position again:

| restarts | recovered under 2 Å | best RMSD | time |
|---:|---:|---:|---:|
| 20 | 6/10 | 0.20 Å | 1.9 s |
| 80 | **9/10** | 0.18 Å | 7.5 s |

The successful runs land at 0.2–0.3 Å and score *better* than the crystal pose.
The failures score far worse (−0.05 to −10 against −21), so a failed search is
visible without the answer key — which is why taking the best score across
restarts works, and there is a test asserting exactly that.

**What it is not.** This is the Vina *scoring form*, not AutoDock Vina the
program. The ligand is rigid within a conformer, with torsional freedom
approximated by docking several conformers. The numbers are not interchangeable
with Vina's own output.

`src/real_evaluator.py` puts it behind the existing evaluator interface, so a
campaign measures by docking with **no change to any planner, acquisition
function, surrogate or provenance record**. That is the domain-agnostic claim,
demonstrated instead of asserted. Cost is timed, not declared.

```bash
python tests/test_docking.py          # includes the redocking validation
python experiments/method_disagreement.py --compounds 500
```

---

## The question that could have invalidated everything

`evaluators.py` says every method is a noisy view of one shared truth:
`y = ρz + √(1−ρ²)·noise`. Under that model a cheap method is a *blurrier copy*
of an expensive one — two methods are never right about different compounds,
only vaguer about all of them. And under that model, buying many cheap
measurements almost has to win, which is what every method-selection experiment
here concluded.

So the conclusion might belong to the model rather than to screening. With a
real engine this is finally testable: run two scoring functions over the **same
poses**, regress one on the other, and try to predict the residual **from the
molecule**. Independent noise cannot be predicted. Systematic bias can.

500 real compounds, docked into the ABL1 pocket:

| method A | method B | relationship | residual R² | verdict |
|---|---|---|---:|---|
| Vina | Vinardo | two tunings of one scoring form | 0.023 | noise-like |
| Vina | 2D similarity | structure- vs ligand-based | 0.090 | borderline |
| Vinardo | 2D similarity | structure- vs ligand-based | 0.106 | systematic |

**The disagreement becomes more systematic as the methods become less alike.**
That gradient is the finding, and it is in the direction the criticism
predicted. It is *not* a clean verdict: the two cross-class numbers straddle the
0.10 threshold, and two measurements either side of a line chosen in advance
prove little. What survives is the ordering, not the labels.

What it means for the rest of this repository:

1. For methods that differ the way Vina and Vinardo do, the model is adequate.
2. For methods that differ the way docking and retrieval do, it is doubtful —
   and the evaluator ladder spans exactly that range. **The assumption is least
   safe precisely where the ladder is most interesting.**
3. So the headline negative — `always_docking` beats every adaptive strategy —
   is **weakened but not overturned**. It was measured across method classes
   under an assumption that looks worse across classes. That does not make the
   opposite true; it means the result is less settled than it reads.

The way to settle it is to stop generating the cheap rungs and measure them.
Full analysis in
[`examples/method_disagreement/report.md`](examples/method_disagreement/report.md).

---

## Measured docking scores, and a result that did not survive them

Everything in the sections below was found on `affinity_model` -- a documented
function of descriptors and chemotype similarity. It was honest about being a
model, and every number carried an asterisk.

`src/real_data.py` removes the asterisk. It loads **real AutoDock Vina scores**:
subsets of the Enamine library docked against AmpC beta-lactamase, published
with MolPAL (Graff, Shakhnovich & Coley, *Chemical Science* 2021) -- the paper
this project already cites as the proof that pool-based active learning works
at scale.

```bash
python experiments/real_scores.py --seeds 6
```

### Ties, and why the metric had to change first

AutoDock Vina reports to 0.1 kcal/mol. The synthetic landscapes are continuous.
On the real set at k=10, **11 compounds share the cutoff score and only 1 falls
inside the `argsort` top-10** -- so ten compounds exactly as good as the tenth
best were being counted as misses. `recall_at_k` was partly measuring a coin
flip the campaign never saw.

`recall_at_tie_aware` scores a shortlist entry on whether it clears the k-th
best true value. With no ties it is *identical* to the old metric -- there is a
test asserting that over random shortlists -- so nothing already reported moves.
Both are reported side by side so the gap is visible rather than silently
corrected. This is the kind of thing that only shows up when you stop
simulating.

### Three questions, three different answers

| question | synthetic | real (AmpC) |
|---|---|---|
| Does active learning beat random? | yes | **yes, 4.1x** (0.261 vs 0.063) |
| Does the posterior shortlist help? | **+0.065, p = 1.6e-08** | **+0.003, p = 0.24** |
| Does recall fall as budget rises? | yes, 0.058 | **yes, 0.050** |

**The floor holds.** Docking-guided selection recovers four times as much of
the true top-k as random selection on a measured landscape. If that had failed,
most of this repository would have been worth deleting.

**The posterior shortlist result did not survive.** On synthetic data
`posterior_lcb` beat the raw rule by 0.065 at p = 1.6e-08 -- as clean as a
result gets here. On real scores the same policy is +0.003 at p = 0.24, winning
10 of 108 paired settings and *tying 94 of them*. The policies barely produce
different shortlists on a real landscape.

I am leaving the synthetic sections below as they were written, and marking them
rather than deleting them, because the useful artefact is the pair: a result
that looked established on a modelled landscape and evaporated on a measured
one. The honest reading is that **the v0.5.0 claim was a property of the
synthetic landscape's smoothness**, which lets a lucky reading travel further up
a ranking than a quantised real score can. It should not be repeated as a
finding.

**The unexplained thing is now harder to dismiss.** Recall still falls as the
budget rises on real data -- worst drop 0.050 at k=10, against 0.058 on
synthetic. That one is not an artefact of the simulator. It is a property of
ranking by noisy measurements under selection, it survives on measured docking
scores, and it is still unexplained.

### What is still simulated

The **ladder**. This dataset has one column of docking scores, and one column
cannot disagree with itself, so the cheap rungs are still degraded copies of the
real one. That is why `method_selection` is **not** re-run on this data:
comparing methods on a simulated disagreement, dressed in a real dataset's name,
would look more real without being more real.

So: questions about *which compound to measure* and *how to rank what was
measured* now run against a real objective. Questions about *which method to
use* do not. MF-PCBA, whose primary screen and confirmatory dose-response are a
genuine two-rung ladder, is the right dataset for those and could not be reached
from this environment -- `from_score_table` loads it in one call when it can be.

---

### The shortlist is a decision too, and it was the wrong one

That second finding -- recall falling as the budget rises -- named a fix the
framework did not implement: build the shortlist from a model's posterior
rather than from raw measurements. `src/shortlist.py` implements it.

In standardised units an evaluator of fidelity `rho` reports
`y | z ~ N(rho*z, 1-rho^2)`, which read as evidence about the truth is a
Gaussian observation of mean `y/rho` and precision `rho^2/(1-rho^2)`. A
low-fidelity reading therefore carries little weight and an assay carries almost
all of it, with no tuning constant anywhere. Pool every measurement a compound
has, combine with a prior from the surrogate, and rank by the posterior.

```bash
python experiments/shortlist_policy.py --seeds 6
python run_screening.py --target egfr --score-every-shortlist-policy
```

Every policy is scored on the **same campaigns** -- re-ranking evidence already
paid for -- so no campaign is run twice and any difference is the decision rule
and nothing else.

| policy | mean recall | mean worst inversion |
|---|---:|---:|
| `raw` (the previous rule) | 0.455 | 0.058 |
| `posterior` | 0.486 | 0.056 |
| `posterior_flat` (ablation) | 0.455 | 0.058 |
| `posterior_lcb` | **0.520** | **0.049** |

`posterior` beat `raw` on 70 of 108 paired settings and lost on 8, Wilcoxon
**p = 1.6e-08**. Three recall points for no extra compute, from reading the
measurements you already have more carefully.

**But it did not fix what it was written to fix.** The worst inversion went
0.058 to 0.056, which is nothing. Half the diagnosis held, and it was the less
interesting half: shrinking a lucky reading toward the model only helps if the
model is right, and the model is fitted on the same measurements -- at a higher
budget it is fitted on *more* mediocre compounds, not better ones. Whatever
makes recall fall as the budget rises survives the correction. That is left
named and unexplained rather than quietly dropped.

**The best policy was not the hypothesis.** `posterior_lcb` -- posterior mean
*minus one standard deviation* -- scores 0.520 and has the lowest inversion of
any policy.

> **Superseded.** This did not replicate on measured docking scores: +0.003 at
> p = 0.24, against +0.065 at p = 1.6e-08 here. See the real-data section above.
> Kept as written because the pair is the useful artefact. A compound with one lucky high reading has a wide posterior, so the
penalty lands hardest exactly where the bias lives. Handing a chemist what is
*reliably* good beats handing over what is *probably best*. That is a usable
recommendation and it came out of an experiment aimed at something else.

The ablation is worth stating plainly: with a single evaluator every reading
shares one fidelity, so `posterior_flat` is a monotone transform of `raw` and
scores identically -- which is a check on the arithmetic, not a result. The
whole gain in that regime comes from the surrogate prior. The two separate only
once a campaign mixes rungs.

---

## The cost ladder is now cited, not invented

The weakest assumption in 0.4.0 was stated in its own README: *"if co-folding is
three times the price of docking rather than eight, the arithmetic changes
completely."* It is not three, and it is not eight.

```bash
python run_screening.py --target egfr --cost-model literature
python experiments/method_selection.py --cost-model literature --seeds 6
```

`src/cost_models.py` holds two calibrations. `synthetic` is the original
ladder, byte-identical -- asserted by a test, because every number already
reported has to keep reproducing. `literature` prices each rung from published
2026 measurements and records the source on the rung itself:

| rung | synthetic | literature | measured |
|---|---:|---:|---|
| `retrieval` | 0.002 | 0.002 | DrugCLIP: pre-encode once, then a matrix multiply |
| `ml_score` | 0.05 | 0.01 | PyRMD2Dock: 672 classifiers screened ~46M compounds |
| `docking` | 1.0 | 1.0 | EXSCALATE: 2.2k ligands/sec/node |
| `cofolding` | 8.0 | **68.0** | Boltz-2: ~74-100 s/ligand on one GPU, ~1,000 ligands/day |
| `assay` | 400 | 2000 | PyRMD2Dock CD28: 150 compounds purchased, 12 hits |

`GPU_CPU_PRICE_RATIO` (default 4) is exposed rather than buried, because it is
the one number here a reader may reasonably disagree with and the conclusion
moves with it.

**The part that is not just a bigger number.** Re-pricing co-folding upward only
makes an existing negative more negative. The more interesting thing the 2026
benchmarks show is that co-folding's accuracy is not a per-target lottery -- it
is structured by *what you point it at*. Strong within a congeneric hit-to-lead
series (Pearson R around 0.66 on an FEP+ subset, competitive with ABFE on
OpenFE). Weak on diverse ultra-large hit lists -- the ULVSH benchmark, 943
compounds from ten campaigns, 427 confirmed binders against 516 non-binders, all
assayed. Fails outright when asked which of several targets a ligand prefers.
Classical docking has roughly the opposite shape: usable enrichment over a
diverse library, poor at ranking close analogues.

So a rung's fidelity may now depend on the **chemical homogeneity of the batch**
it is measuring, which the campaign computes and passes down. Co-folding
improves on a focused series; docking degrades slightly within one. That turns
method selection into a *phase* decision -- explore broadly early, refine within
a series late -- which is a sharper and more testable version of the premise
than the one this project started with, because it names what the choice depends
on.

Honesty about what that is: the costs are measurements and are cited. The
*shape* of the fidelity response is a model of a published pattern, not a
measured curve -- nobody has published fidelity as a function of batch
homogeneity, and this interpolates between endpoints measured on different
benchmarks. The slopes are zero in the synthetic ladder, so nothing moves unless
asked, and any result that depends on them can be identified as depending on
them.

### The phase question, finally asked — and answered no

v0.5.0 built the mechanism for this and never ran the experiment. `phase_dependent.py`
runs it: dock broadly, then spend the tail of the budget co-folding a small,
focused batch of analogues around the best thing found — the regime the 2026
benchmarks say co-folding is actually strong in.

Four strategies, 4 landscapes x 6 paired seeds x 2 GPU:CPU price ratios. The
control is the point: `switch_late_flat` is the identical strategy with the
ladder's fidelity slopes turned off, which separates "the expensive method is
better here" from "concentrating late spend on analogues is better".

| strategy | recall @ 17x | recall @ 68x | co-folded compounds |
|---|---:|---:|---:|
| `all_docking` | 0.545 | 0.538 | 0 |
| `switch_late` | 0.547 | 0.547 | 20 / 5 |
| `switch_late_flat` | 0.522 | 0.523 | 20 / 5 |
| `all_cofolding` | 0.034 | 0.007 | 58 / 14 |

**No.** At the cheaper price it is +0.002 (p = 0.32). At the expensive one it is
+0.008 with p = 0.038 — statistically significant and far below the 0.01 this
repository treats as material, winning 5 of 24 paired runs with the rest ties,
which is exactly how a signed-rank test finds significance in an effect nobody
would act on. Reported as a null.

This was the last place the premise had to win. Even where the expensive method
is at its strongest and the batch is as focused as the campaign can make it, the
compounds it cannot afford to measure outweigh the accuracy it buys.

The control is worth reading too: `switch_late` beats `switch_late_flat` by
+0.025 and +0.023 — so what little the strategy gains comes from the **modelled**
fidelity slopes, the one uncited part of the ladder, and not from a measurement.
That is a hypothesis the ladder encodes, not evidence for it.

### The result: the negative survives, and strengthens

The whole experiment re-run over 12 landscapes x 5 strategies x 6 paired seeds,
changing nothing but the ladder:

| strategy | synthetic | literature | change |
|---|---:|---:|---:|
| `always_docking` | 0.504 | **0.467** | -0.037 |
| `cascade` | 0.379 | 0.381 | +0.002 |
| `always_cofolding` | 0.073 | **0.014** | -0.059 |
| `bandit` | 0.059 | 0.047 | -0.012 |
| `always_ml_score` | 0.010 | 0.010 | 0.000 |

One fixed method is still best on **all twelve** landscapes under both ladders,
and no adaptive strategy beat the best fixed method anywhere at p < 0.05 under
either. The recalibration was done hoping for the opposite; the README's own
hedge was that the cost model might be wrong in the direction that would rescue
the premise. **It was wrong in the other direction.** At 68 docking runs a
compound, co-folding can barely measure anything inside the budget, so a metric
built on covering a shortlist has nothing to score it with.

**What it does change is where the question lives.** `cascade` is almost
unmoved (0.379 to 0.381) because it spends most of its budget on docking either
way. "Which method for this target" is now settled at these prices -- docking,
everywhere. The live question is whether an expensive method can earn its place
on a **small, focused batch late in a campaign**, which is the regime the 2026
benchmarks say co-folding is actually good in, and which the phase-dependent
fidelity exists to make testable. **That experiment is not run here**, and it is
the first thing to do next.

Full side-by-side in [`examples/cost_model_comparison.md`](examples/cost_model_comparison.md).

---

## Which target should the budget go to at all?

Every decision above happens inside one campaign. A lab faces an earlier one.

A target-discovery pipeline does not nominate one protein. The Hayat lab's
NephroAIX knowledge graph -- 2.1 million associations over 170k nodes, with
single-cell transcriptomics from ~300k cells projected onto it -- reports around
1,900 disease-associated sub-networks and the targets implicated by them. Nobody
docks a library against 1,900 targets. Something chooses, and today that choice
is made once, by hand, before any screening evidence exists.

But screening evidence arrives continuously. Three rounds in, you know something
you did not know when you chose: whether anything is there.

```bash
python experiments/portfolio_allocation.py --seeds 6
```

`src/portfolio.py` makes **targets** the arms. Four allocators, with
within-target planning held identical across all of them so a win cannot come
from somewhere else:

| allocator | decides |
|---|---|
| `uniform` | split the budget evenly -- a strong floor, not a strawman |
| `greedy_prior` | everything to the top-ranked target: a nomination ranking taken at face value |
| `bandit_target` | UCB1 over targets, warm-started from the prior |
| `hit_seeking` | move on once a target has produced a confirmed hit |

Each target carries a prior standing in for expression specificity,
druggability and known-ligand density, generated with a **stated correlation to
its true yield** -- because that correlation is the experiment, not a detail of
it. At 1.0 the prior is an oracle and `greedy_prior` must win; at 0.0 it is
noise and only in-campaign evidence can help. A real nomination pipeline sits
in between. Reporting a win without sweeping that parameter would be reporting
a property of one arbitrary setting.

The headline metric is **targets with at least one confirmed hit**: what a lab
with many candidates and one budget actually wants, as against depth on any
single one. `greedy_prior` is in the comparison to show what that costs -- it
can score well on total hits and badly on the metric that matters.

### The result: an even split is very hard to beat

**2 portfolio sizes x 3 prior correlations x 4 allocators x 6 paired seeds.**
Targets with at least one confirmed hit, against `uniform`:

| allocator | 4 targets | 9 targets | best single-target recall |
|---|---:|---:|---:|
| `uniform` | 4.00 | 8.50 | 0.53 |
| `bandit_target` | 4.00 (+0.00) | 8.50 (+0.00) | 0.48 |
| `hit_seeking` | 4.00 (+0.00) | 9.00 (+0.50, p=0.25) | 0.49 |
| `greedy_prior` | **1.00 (-3.00, p=0.031)** | **1.00 (-7.50, p=0.031)** | **1.00** |

**No adaptive allocator beat an even split at p < 0.05 anywhere.** Three of
eighteen comparisons came out positive on the mean; none survived a signed-rank
test. The closest is `hit_seeking` at nine targets -- +0.50 targets, p = 0.25 --
which is the direction the premise predicts and is not a result at six seeds.
Reported as a negative, the same way the method-selection experiment was.

**The sharper finding is the one nobody was looking for.** `greedy_prior` --
take the nomination ranking at face value and screen the top target -- is the
worst policy tested by a wide margin, **and it stays worst at prior correlation
0.9, where the ranking is nearly an oracle**. Accuracy is not the problem. The
objective is. A budget spent entirely on the best target finds hits on one
target; a lab holding a list of candidates wanted to know about more than one.
`greedy_prior` has the best single-target recall in every single block (1.00)
and the worst coverage in every single block. It wins what it optimises and
loses what was asked for.

That is actionable without building an allocator at all: **if the goal is
coverage across nominated targets, a nomination ranking should not be used as a
spending policy, even when it is good.** Decide how many targets to cover
first; let the ranking choose which ones.

Where to look next is named rather than guessed: the only regime where an even
split can run out of rounds is more targets per unit of budget -- which is the
regime a real nomination pipeline is in, with a shortlist of hundreds rather
than nine.

**What this means for the real project.** Three honest readings. Reading 1 has
since been **tested and ruled out** -- see the literature-calibrated ladder
below: the real cost ratio is 68x, not 3x, and the negative strengthens.
Readings 2 and 3 still stand, and choosing between them needs real docking
scores rather than this simulator:

1. The premise may hold in reality and not here, because this cost model is
   invented. If co-folding is three times the price of docking rather than
   eight, the arithmetic changes completely.
2. The premise may hold at a different operating point — early hit-finding
   where a handful of confirmed leads matters more than recall of a broad
   shortlist.
3. The premise may be weaker than the reading list suggests, and the sensible
   default really is "dock everything you can afford."

The useful thing this harness contributes is that the question is now *askable*
with a number attached, and that the answer it currently gives is not the
flattering one.

The harness reports paired differences against **the best fixed method on each
target**, with a Wilcoxon signed-rank test and a bootstrap confidence interval,
and states plainly whether the best fixed method was the same one everywhere. If
it was, the orchestration layer is unnecessary here and the report says so.

### Eight experiments that can fail

```bash
python experiments/llm_ablation.py --seeds 6       # needs a key once, then replays free
python experiments/diversity_ablation.py --seeds 8
```

**Does the posterior shortlist help?** `shortlist_policy.py`, above. Four
ranking rules on identical campaigns, nothing measured twice. Answered yes on
synthetic data and **no** on measured docking scores -- see `real_scores.py`.

**Does any of it hold on real data?** `real_scores.py`, above. Measured
AutoDock Vina output, three questions, three different answers.

**Can an expensive method earn its place late in a campaign?**
`phase_dependent.py` -- the question the literature ladder was built to ask,
with a control that turns the modelled part of the ladder off.

**Does choosing the target beat splitting the budget?** `portfolio_allocation.py`,
above, swept over how well the prior predicts yield.

**Is the LLM planner reading the state?** It runs the same campaigns three ways:
the planner sees the true state, a shuffled state (same fields, permuted
values), or no state at all. A model asked to plan will always return a
confident strategy and a fluent justification; if `real` does not beat
`shuffled`, those justifications are narration written after the fact. Every
prompt and reply is cached to disk, so repeat runs are free and exactly
reproducible — which is what makes running this over enough seeds affordable,
and why the LLM planner is no longer excluded from benchmarking for cost.

**Does diversity batching help?** Varies one number and nothing else. A
confidence interval spanning zero is reported as a result, not a failure.

---

## Planners

| planner | decides | why it exists |
|---|---|---|
| `random` | nothing | the floor |
| `classical_bo` | fixed GP + Expected Improvement | the baseline adaptivity must beat |
| `heuristic` | an adaptive schedule | explore early, refine late, break plateaus |
| `always_<rung>` | commits to one method | every paper on the reading list is one of these |
| `cascade` | cheap triage, then confirm | the DrugCLIP/AdaptiveFlow pipeline as a decision rule |
| `bandit` | UCB1 over the evaluator menu | the principled non-LLM way to choose a method |
| `llm` | Claude reads the state and chooses | the thing being tested |

`bandit` is there because "better than nothing" is not the bar. Before claiming
a language model is good at choosing methods, it is worth knowing what a
textbook bandit does with the same choice.

Its reward is also a cautionary tale left in the comments: rewarding *any*
improvement per unit cost is trivially won by a near-free method that produces a
tiny gain for a tiny price, and the bandit duly learned to spend entire
campaigns on a rung that cannot confirm anything. The reward is now progress in
the best **confirmed** value per unit cost. That was a reward-specification bug,
not a finding about bandits.

### The LLM planner

Three things are deliberate:

- **The menu is data.** The tool list in the prompt is rendered from the live
  `ToolRegistry`. Registering a lab's docking wrapper changes what the agent can
  choose without editing the planner — a claim an earlier version made in the
  README while hard-coding the menu in the prompt string.
- **Decisions are cached**, keyed by a hash of the prompt, so campaigns replay
  exactly and for free.
- **Output is clamped.** An unknown acquisition function, a thousand-compound
  batch or an invented evaluator degrades to a legal decision; any API or parse
  failure falls back to the deterministic planner.

---

## The human checkpoint

DrugCLIP reports roughly a 10% hit rate from its fully automated pipeline and
roughly 17.5% when human experts chose what to take forward. That gap is a
measurable target for an orchestration layer, and closing it needs a seam a
chemist can reach into — plus a record of what they did when they reached.

Before any budget is spent, the proposed batch passes a reviewer that may
approve, veto or reorder it. Every override is logged with a reason, and vetoed
compounds are not proposed again. `RuleBasedReviewer` stands in for expert
triage using RDKit's PAINS substructure alerts and property limits; it is a
caricature of a medicinal chemist and labelled as one. `CallbackReviewer` wraps
any function, including a real person.

---

## Reproducibility on a cluster

Every run writes a manifest: configuration, its hash, the library hash, the
seeds, library versions, the git commit, and the evaluator ladder with its
fidelities. Every round checkpoints every measurement, the cost ledger, the
reviewer's blocklist and both generators' internal state.

```bash
python run_screening.py --target egfr --out runs/egfr --stop-after-rounds 6
python run_screening.py --target egfr --out runs/egfr --resume
```

A campaign split across wall-time slots produces exactly the result an
uninterrupted run would have — `test_chunked_campaign_matches_an_uninterrupted_one`
asserts the ledgers, recall, evaluator sequence and per-round costs are
identical. Resuming into a different configuration is refused rather than
silently producing a mixture of two experiments. `slurm/array_campaign.sbatch`
runs the whole thing as an array job.

---

## The 3D viewer

```bash
python tools/build_viewer_data.py      # exports campaigns + MMFF conformers
# then open viewer/docking_bench.html
```

A campaign readout beside a rigid-body docking engine that runs in the browser:
Vina-style scoring terms evaluated on precomputed interaction grids, searched by
a coarse scan over cavity space followed by annealing and local descent.

It can be checked, which is the only reason to trust it. "Redock crystal ligand"
removes imatinib from its known position in ABL1 (PDB 1IEP) and asks the engine
to find it again; across ten seeds offline it recovered the crystallographic
pose to about 0.3 Å in eight runs and fell into a secondary pocket in two. The
viewer shows whichever you get.

Limits, stated rather than hidden: the ligand is rigid, so torsional
flexibility — most of what makes docking hard — is not searched; the receptor is
rigid too; desolvation and electrostatics are absent; scores are in arbitrary
units, not kcal/mol. The embedded protein is ABL1 while the campaigns target
EGFR, CDK2 and c-Met, because ABL1 is the kinase with a bundled, validated
docking set-up. All are kinases with similar ATP sites, so placing these
compounds is chemically meaningful — but a pose there is not a prediction about
the campaign's target.

---

## The original box benchmark, unchanged

The continuous-optimisation half of this repository is untouched, including the
finding it exists to report:

| planner | mean gap closed |
|---|---:|
| `random` | 0.356 |
| `classical_bo` | 0.668 |
| `heuristic` | **0.703** |

Model-based planning decisively beats random search (p < 0.001 on the harder
landscapes). The adaptive agent is **not** demonstrably better than textbook
Bayesian optimisation: at 10 seeds it looked like a clear winner (+0.165 on
concrete), and doubling to 20 seeds shrank that to +0.047 with p = 0.445. The
apparent advantage was mostly noise.

That experience is why this repository reports spread everywhere. None of the
four virtual-screening papers that motivated the screening half runs anything
twice: every comparison in them rests on a single enrichment factor, a single
hit rate, a single concordance index. The benchmark harness here pairs every
strategy by seed, tests differences with Wilcoxon, and attaches bootstrap
confidence intervals.

---

## Scaling limits

Stated plainly, because the benchmarks here are small:

- `GPSurrogate` is scikit-learn's GP: cubic in the number of observations and
  refitted from scratch each round. It is the right model for tens of points and
  will not survive ten thousand. Use `ensemble_mlp` past a few hundred.
- `EnsembleMLPSurrogate` is the one built for fingerprint-scale features —
  independently initialised networks with the spread of their predictions
  standing in for a posterior.
- Candidate scoring is dense over a sampled subset of the library. Libraries in
  the billions need the tranche-style pruning AdaptiveFlow describes before this
  loop is reached; nothing here does that yet.
- The browser docking engine handles one pocket and a rigid ligand. It is a
  demonstration, not a screening tool.
- The posterior shortlist refits a surrogate over everything measured, once, at
  the end of a campaign. Cheap beside the measurements it re-ranks; past tens of
  thousands of compounds it wants the same `ensemble_mlp` treatment as the loop.
- `portfolio.py` runs its targets in one process, sequentially. The real version
  is one SLURM job per target with the allocator reading their checkpoints --
  which the existing checkpoint/resume machinery supports and nothing here yet
  wires together.
- Nothing in the portfolio layer reads an actual knowledge graph. The priors are
  generated with a stated correlation to the truth, which is the right way to
  *test* an allocator and no substitute for connecting one.

---

## Project layout

```
src/
  objective.py            box Objective + budget-counting Oracle + PoolObjective
  pool.py                 molecular libraries, featurisation, bundled real chemistry
  objectives/screening.py EGFR/CDK2/c-Met targets, affinity model, score-table adapter
  evaluators.py           the cost/fidelity ladder, cost ledger, multi-fidelity oracle
  metrics.py              shortlist recall, enrichment, BEDROC, cost-to-recall
  diversity.py            max-min batch selection
  surrogate.py            random forest / GP / ensemble MLP, all fidelity-weighted
  acquisition.py          UCB, EI, greedy, explore + cost-aware variants
  planners.py             random / classical BO / heuristic / cascade / bandit / LLM
  shortlist.py            posterior over the truth; four ways to pick what to hand over
  cost_models.py          synthetic vs literature-calibrated ladders, with sources
  portfolio.py            targets as arms: one budget across many candidate targets
  real_data.py            measured AutoDock Vina scores; the simulator's replacement
  docking.py              a real docking engine: grid, conformers, pose search
  real_evaluator.py       campaigns that measure by docking instead of by noise
  disagreement.py         is the shared-truth model right? the test that can fail
  human.py                reviewer channel: PAINS alerts, property triage, overrides
  campaign.py             the box campaign loop
  screening_campaign.py   the pool-based, cost-budgeted campaign loop
  benchmark.py            box benchmark with paired statistics
  screening_benchmark.py  screening benchmark: Wilcoxon + bootstrap + method selection
experiments/              method selection, cost sensitivity, shortlist policy,
                          portfolio allocation, real scores, phase dependence,
                          LLM ablation, diversity ablation
viewer/                   dock.js engine + docking_bench.html
site/                     deployed page; decisions.js draws the decision panels,
                          i18n.js carries English / German / Turkish and the
                          "how to read this" explanations
slurm/                    array job that exercises checkpoint/resume
tools/                    viewer + decision data export, browser tests
tests/                    126 tests, plus 38 browser checks in real Chrome
```

## Licence

**Copyright (c) 2026 Arif Onur Alp. All rights reserved.** The source is public
so it can be read and evaluated; it is not licensed for reuse. You may read it,
run it locally to reproduce the results reported here, and quote short excerpts
with attribution. Anything beyond that needs permission, which is usually given
for academic use — see [LICENSE](LICENSE).

Bundled third-party components keep their own licences and are unaffected by
the above; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### A note on what a licence can and cannot do

A web app cannot be made uncopyable. The browser has to receive the JavaScript
in order to run it, so anyone who loads the deployed page already has the
source, and minifying it only costs a determined reader a few minutes. What a
licence does is make reuse *a decision someone has to defend*, rather than an
assumption. For work like this, public authorship with timestamps — a git
history, a dated deployment — is the practical protection against someone
passing it off as their own, and this notice is the legal one.

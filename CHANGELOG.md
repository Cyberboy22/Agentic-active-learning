# Changelog

## 0.7.0

There is a real docking engine in the loop, and the assumption underneath every
negative result in this repository has finally been tested.

### A docking engine, not a noise model -- `src/docking.py`

Every version before this measured through `evaluators.py`, which takes a true
value and adds Gaussian noise. A reader opening the code looking for a docking
program did not find one.

This is a Python port of `viewer/dock.js`: a precomputed energy grid over the
pocket, RDKit conformers as rigid bodies, Monte-Carlo restarts with local
refinement, and the published Vina functional form.

Validated the way a docking engine has to be -- remove imatinib from ABL1 and
make it find its own position again. **9 of 10 runs under 2 A at 80 restarts**,
landing at 0.18-0.31 A and scoring better than the crystal pose. The failures
score far worse, so a failed search is visible without the answer key; there is
a test asserting that, because it is what makes best-of-restarts valid.

It is the Vina *scoring form*, not AutoDock Vina the program: rigid conformers,
torsional freedom approximated by docking several of them. Not interchangeable
with Vina's own numbers, and said so in the module docstring.

`src/real_evaluator.py` puts it behind the existing interface, so a campaign
measures by docking with no change to any planner, surrogate, acquisition
function or provenance record. Cost is timed rather than declared.

### The test that could have invalidated the project -- `src/disagreement.py`

`evaluators.py` models every method as a noisy view of one shared truth. Under
that model a cheap method is a blurrier copy of an expensive one, and buying
many cheap measurements almost has to win -- which is what every
method-selection experiment here concluded. So the conclusion might have
belonged to the model rather than to screening.

Now testable: run two scoring functions over the same poses, regress one on the
other, and try to predict the residual **from the molecule**. Noise cannot be
predicted; systematic bias can. 500 real compounds, docked:

| method A | method B | relationship | residual R2 |
|---|---|---|---:|
| Vina | Vinardo | two tunings of one scoring form | 0.023 |
| Vina | 2D similarity | structure- vs ligand-based | 0.090 |
| Vinardo | 2D similarity | structure- vs ligand-based | 0.106 |

**The disagreement becomes more systematic as the methods become less alike.**
The gradient is the finding and it is in the direction the criticism predicted.
It is not a clean verdict -- the cross-class numbers straddle the 0.10
threshold, and two points either side of a line chosen in advance prove little.
The ordering survives; the labels do not.

Consequence, stated plainly: the headline negative is **weakened but not
overturned**. It was measured across a ladder spanning method classes, under an
assumption that looks worse across classes. The assumption is least safe exactly
where the ladder is most interesting.

### A bug the first version of the test did not catch

`_RealEvaluator` had fidelity 1.0, so `Evaluator.measure` returned the
objective's true value exactly and **both rungs handed back the same number** --
the ladder was one method wearing two labels. Every test passed; the campaign
ran; every value was finite. The test that caught it asserts the oracle returns
each method's *own* score and that the two differ. Fidelity is now measured as
each method's agreement with the truth convention rather than assumed.

### Tests: 99 -> 126

New: `test_docking.py` (12, including the redocking validation),
`test_disagreement.py` (6, validated against hand-built worlds where the answer
is known in advance), `test_real_evaluator.py` (9).


## 0.6.0

The simulator is gone from the questions it could distort, one v0.5.0 claim is
**withdrawn**, the site speaks three languages and explains itself, and the
phase question that v0.5.0 set up is finally asked.

### Real docking scores -- `src/real_data.py`

Loads measured **AutoDock Vina** output: subsets of the Enamine library docked
against AmpC beta-lactamase, published with MolPAL (Graff, Shakhnovich & Coley,
*Chemical Science* 2021). Fetch, checksum, score-stratified subsampling that
cannot drop the top of the distribution, and provenance carried on the
objective so any report built from it can say where its numbers came from.

### A metric that was partly measuring a coin flip

Vina reports to 0.1 kcal/mol; the synthetic landscapes are continuous. On the
real set at k=10, **11 compounds share the cutoff score and only 1 falls inside
the `argsort` top-10** -- ten compounds exactly as good as the tenth best were
scored as misses.

`recall_at_tie_aware` scores a shortlist entry on whether it clears the k-th
best true value. With no ties it is *identical* to the old metric (there is a
test asserting it over random shortlists), so nothing already reported moves.
Both are now reported side by side.

### The v0.5.0 posterior-shortlist result is withdrawn

| question | synthetic | real (AmpC) |
|---|---|---|
| active learning beats random | yes | **yes, 4.1x** (0.261 vs 0.063) |
| posterior shortlist helps | **+0.065, p = 1.6e-08** | **+0.003, p = 0.24** |
| recall falls as budget rises | yes, 0.058 | **yes, 0.050** |

The floor holds: docking-guided selection recovers four times as much of the
true top-k as random on a measured landscape.

The headline claim does not. `posterior_lcb` beat the raw rule by 0.065 at
p = 1.6e-08 on synthetic data -- as clean as anything in this repository -- and
is +0.003 at p = 0.24 on real scores, winning 10 of 108 paired settings and
*tying 94*. The v0.5.0 sections are kept as written and marked rather than
deleted, because the pair is the useful artefact: a result that looked
established on a modelled landscape and evaporated on a measured one. The most
likely cause is the synthetic landscape's smoothness, which lets a lucky
reading travel further up a ranking than a quantised real score can.

The unexplained finding, by contrast, **survived**: recall still falls as the
budget rises on real data (0.050 against 0.058). That one is not an artefact of
the simulator.

### The ladder is still simulated, and `method_selection` was not re-run

One column of docking scores cannot disagree with itself. Comparing methods on
a simulated disagreement wearing a real dataset's name would look more real
without being more real. MF-PCBA is the right dataset for that and was not
reachable from this environment.

### Three languages, and a page that explains itself -- `site/i18n.js`

English, German and Turkish, with a "what this is and how to read it" panel and
a per-panel explanation of what to look at and what would count as it being
wrong. Technical vocabulary stays in the form each language's practitioners
use. Driven by `tools/i18n_browser_test.js` -- 23 checks in real Chrome
asserting that no translated element renders blank, that the three languages
genuinely differ, that the explanations are substantial rather than labels, and
that a choice survives a reload.

Written test-first. The first attempt at `i18n.js` was written before its test,
and was deleted and rebuilt from a failing one.

### Target evidence can come from a file -- `portfolio.priors_from_table`

The seam a real nomination pipeline plugs into. Column names are mapped rather
than fixed, because every knowledge graph names these differently. Loaded
priors are marked `is_synthetic=False`, which is the only thing distinguishing
a real nomination from a generated one, and it travels into the report. Refuses
a missing value rather than treating it as zero, and refuses an out-of-range
one rather than silently clipping.

### Tests: 83 -> 99, plus 38 browser checks

New: `test_real_data.py` (13), three adapter tests in `test_portfolio.py`, two
prior-floor tests in `test_shortlist.py`, and `i18n_browser_test.js` (23).

The one worth naming is `test_tie_aware_recall_is_identical_without_ties`: it
is what makes the metric change safe to apply retroactively, by proving the new
metric cannot move a number the old one produced on a continuous landscape.


## 0.5.0

Three decisions the previous version made implicitly are now made explicitly,
measured, and allowed to fail: **how the shortlist is chosen**, **what the
ladder actually costs**, and **which target the budget goes to at all**.

### The shortlist is a decision, not a readout

0.4.0 reported a finding it could not explain: on `egfr#1` at k=10, recall
*fell* from 0.633 to 0.367 when the docking budget was quadrupled. More
measurement, worse shortlist. The diagnosis in the README was selection bias --
the winner's curse -- and the fix it named was never built.

`src/shortlist.py` builds it. Writing everything in standardised units, an
evaluator of fidelity `rho` reports `y | z ~ N(rho*z, 1-rho^2)`, which read as
evidence about `z` is a Gaussian observation of mean `y/rho` and precision
`rho^2/(1-rho^2)`. Pooling every measurement a compound has with a prior from
the surrogate gives a posterior, and the shortlist is ranked by that instead of
by the raw reading. Four policies ship so the claim can be taken apart: `raw`
(the old rule, still the default), `posterior`, `posterior_lcb`, and
`posterior_flat` -- a flat-prior ablation that isolates how much of any gain is
just fidelity weighting.

**What it found, over 3 landscapes x 3 budgets x 2 shortlist sizes x 6 seeds,
every policy scored on the same campaigns:**

| policy | mean recall | mean worst inversion |
|---|---:|---:|
| `raw` | 0.455 | 0.058 |
| `posterior` | 0.486 | 0.056 |
| `posterior_flat` | 0.455 | 0.058 |
| `posterior_lcb` | **0.520** | **0.049** |

`posterior` beat `raw` on 70 of 108 paired settings and lost on 8 (Wilcoxon
p = 1.6e-08). So the correction is real and it is worth about three recall
points. **But it did not remove the inverted budget curve** -- 0.058 to 0.056
is no change. Half the diagnosis held, and it was the less interesting half:
shrinking a lucky reading toward the model only helps if the model is right,
and the model is fitted on the same measurements, so at a higher budget it is
fitted on *more* mediocre compounds rather than better ones. What actually
drives the inversion is still unnamed, and it is named as unnamed rather than
papered over.

The better result was not the hypothesis. `posterior_lcb` -- rank by the
posterior mean *minus a standard deviation* -- scores 0.520 and has the lowest
inversion of any policy. A compound with one lucky high reading has a wide
posterior, so the penalty falls hardest exactly where the bias lives. Handing
over what is reliably good beats handing over what is probably best.

An earlier version of the report generator called 0.058 -> 0.056 a success
because it was technically a decrease. That logic is now required to clear a
material threshold, because reporting a 3% change as a fix is precisely the
failure this repository exists to avoid.

### The cost ladder is now cited rather than invented

The README has always said the weak assumption was the cost ratio: "if
co-folding is three times the price of docking rather than eight, the
arithmetic changes completely." It is not three. Through 2026 it was measured
repeatedly by people with no stake in this repository, and it is much further
apart than eight.

`src/cost_models.py` carries two calibrations. `synthetic` is the original
ladder, byte-identical -- there is a test asserting it, because every earlier
result has to keep reproducing. `literature` prices the rungs from published
measurements, each rung carrying its source and what was measured on what
hardware:

- Boltz-2 affinity prediction at ~77 s/compound (3CLPro) and ~74 s (TNKS2) on a
  single GH200; ~96-100 s/ligand on an RTX 4500 Ada, restated by the same
  authors as roughly 1,000 ligands per day on one GPU.
- Docking throughput at 2.2k ligands/sec/node from EXSCALATE.

That puts co-folding at **68 docking runs**, not 8, at the default GPU:CPU
price ratio of 4 -- and `GPU_CPU_PRICE_RATIO` is exposed rather than buried
because it is the one number here a reader may reasonably disagree with.

**The whole method-selection experiment re-run under both ladders, changing
nothing else:** `always_docking` 0.504 -> 0.467, `cascade` 0.379 -> 0.381,
`always_cofolding` 0.073 -> **0.014**. One fixed method is still best on all
twelve landscapes under both, and no adaptive strategy beats the best fixed
method anywhere at p < 0.05 under either. The recalibration was done hoping for
the opposite -- the README's hedge was that the cost model might be wrong in
the direction that rescues the premise. It was wrong in the other direction,
and that is reported rather than retried with a friendlier price ratio.

What it changes is where the question lives. At these prices "which method for
this target" is settled: docking, everywhere. What is not settled, and is now
testable, is whether an expensive method earns its place on a small focused
batch late in a campaign -- the regime the 2026 benchmarks say co-folding is
actually good in. Side by side in `examples/cost_model_comparison.md`.

**The part that is not just a bigger number.** Re-pricing co-folding upward
would only make the existing negative more negative. The more interesting thing
the 2026 benchmarks show is that co-folding's accuracy is not a per-target
lottery -- it is structured by what you point it at. Strong on congeneric
hit-to-lead sets (Pearson R ~0.66 on an FEP+ subset); weak on diverse
ultra-large screening hit lists (the ULVSH benchmark: 943 compounds, 427
confirmed binders against 516 non-binders, ten campaigns, all assayed); fails
outright at inverse virtual screening. Classical docking has roughly the
opposite shape.

So a rung's fidelity may now depend on the chemical homogeneity of the batch it
is measuring, and the campaign computes that homogeneity and passes it down.
Co-folding improves on a focused analogue series, docking degrades slightly
within one. This makes method selection a **phase** decision rather than only a
per-target one -- explore broadly early, refine within a series late -- which is
a sharper and more testable version of the project's premise than it started
with. The slopes are a model of a published pattern, not a measured curve, and
they are labelled as the one interpolated thing in the ladder. They are zero in
the synthetic model, so nothing moves unless asked.

### Which target, not just which compound

`src/portfolio.py` lifts the decision one level: arms are **targets**, not
evaluators. A target-discovery pipeline nominates far more proteins than anyone
can screen -- NephroAIX reports around 1,900 disease-associated sub-networks
from 2.1 million associations -- and the choice of which get compute is made
once, by hand, before any screening evidence exists. Screening evidence arrives
continuously, and three rounds in you know something you did not know when you
chose: whether anything is there.

**What it found:** no adaptive allocator beat an even split at p < 0.05 at any
setting tested -- 2 portfolio sizes x 3 prior correlations x 6 paired seeds.
Three of eighteen comparisons came out positive on the mean and none survived a
signed-rank test; the closest was `hit_seeking` at nine targets, +0.50 targets,
p = 0.25. Reported as a negative, like the method-selection result before it.

The sharper finding was not the hypothesis. `greedy_prior` -- take the
nomination ranking at face value and screen the top target -- is the worst
policy by a wide margin (-5.25 targets with a hit against an even split) **and
stays worst at prior correlation 0.9, where the ranking is nearly an oracle**.
It has the best single-target recall in every block (1.00) and the worst
coverage in every block: it wins what it optimises and loses what was asked
for. That is actionable without an allocator at all -- if the goal is coverage
across nominated targets, a nomination ranking should not be used as a spending
policy, however good it is.

Four allocators: `uniform` (split evenly -- a strong floor, not a strawman),
`greedy_prior` (what taking a nomination ranking at face value looks like),
`bandit_target` (UCB1 over targets, warm-started from the prior), and
`hit_seeking` (move on once a target pays out). Within-target planning is
identical for all of them, so a win cannot come from somewhere else.

Each target carries a prior standing in for expression specificity,
druggability and known-ligand density, generated with a **stated correlation**
to its true yield -- because that correlation is the experiment. At 1.0 the
prior is an oracle and `greedy_prior` must win; at 0.0 it is noise. The headline
metric is targets with at least one confirmed hit, which is what a lab with many
candidates and one budget wants, as against depth on any single one.

The budget is enforced globally and exactly; there is a test for it, because
every fixed-budget comparison is meaningless if an allocator can overspend.
There is also a test for the trap this module inherits: a bandit rewarded on raw
improvement per unit cost pours the budget into whichever target has the
cheapest library, exactly as the evaluator bandit once poured it into a rung
that could not confirm anything.

### Everything is visible in the browser

A third panel on the site shows what the campaign *decided* rather than what it
found: the two shortlist rules side by side with the compounds they disagree
about, recall against budget with every inversion shaded, and where a shared
budget went across competing targets. `tools/decisions_browser_test.js` renders
the real page in real Chrome and asserts it drew -- 15 checks, including that
nothing from the data becomes markup, because the compound identifiers on that
panel come from the same external-score-table path that produced a live XSS
once already.

### Tests

**39 -> 83**, plus 15 browser checks. New suites: `test_shortlist.py` (14),
`test_cost_models.py` (14), `test_portfolio.py` (15). The ones worth naming:

- `test_posterior_still_scores_zero_when_the_confirming_method_cannot_recognise`
  re-asserts the metric's harshness for *every* new policy. A posterior that
  leaned on the model hard enough to recover hits it never confirmed would score
  better and mean less.
- `test_synthetic_ladder_is_byte_identical_to_the_original` -- adding a
  calibration must not move a number already reported.
- `test_no_allocator_can_overspend` and `test_allocators_see_no_ground_truth`.
- `test_flat_prior_cannot_reorder_a_single_evaluator_campaign` -- a check on the
  arithmetic: with one fidelity, shrinkage is a monotone transform and must not
  change the ranking. It does not.

One test failed when first written and was wrong rather than the code: it
compared a two-rung pool against a one-rung pool and expected *more* shrinkage
from the one with more evidence. Both directions are now asserted separately.

### One number that was wrong and is now swept

The prior's standard deviation was first floored at 0.15. That is precision 44
against a docking measurement's 2.6 -- about seventeen docking runs of
confidence, from a model fitted on those same runs. At that setting "rank by
the posterior" is very nearly "rank by the surrogate", which is a different and
much weaker claim than the module makes. The floor is now `PRIOR_SD_FLOOR = 0.6`,
set by arithmetic so the model's opinion is worth about one docking run, with a
test pinning it there. `--sweep-prior` varies it: the posterior's gain over
`raw` ranges +0.050 to +0.067 across floors from 0.15 to 2.0, a spread of
0.017, so the result is not an artefact of the knob -- but it is now shown not
to be rather than assumed not to be.


## 0.3.0

Extended the framework from continuous optimisation to **virtual screening**:
a finite library instead of a box, a cost budget instead of a count of
experiments, and a planner that chooses *which method* to spend it with. The
box half is unchanged and its 18 tests still pass.

**Pool objectives.** `PoolObjective` makes the design space the rows of a fixed
candidate table. Every planner, surrogate, acquisition function, report and
provenance record works against it unchanged. Two things improve in the
discrete setting: the optimum is known exactly rather than Monte-Carlo
estimated, and "refine around the best result" becomes analogue search in the
catalogue rather than a Gaussian nudge in coordinate space.

**Real chemistry, offline.** `VirtualScreeningObjective` builds EGFR, CDK2 and
c-Met targets from published ligand sets and the NCI library, both bundled with
RDKit. Affinity comes from an explicitly documented structural-and-property
model — it is not a docking score and not a prediction — except for 24 c-Met
ligands with measured free energies, which are used directly.
`from_score_table` swaps in DOCKSTRING, a lab's own Vina output or assay data
in one call.

**A cost ladder instead of one oracle.** Five rungs from near-free retrieval to
a wet-lab assay, each with a price and a fidelity, where fidelity is the
correlation with truth and is **per target**: the structure-based rungs are
drawn from overlapping ranges independently, so the better method genuinely
differs by target. Budget is cost; measurements carry their fidelity, and
surrogates are fitted with weights accordingly.

**Screening metrics.** Shortlist recall (the headline), enrichment factor,
BEDROC, coverage recall, and cost to reach a given recall.

**New planners.** `cascade` (cheap triage, then confirm — the pipeline the
literature describes), `bandit` (UCB1 over the evaluator menu, the principled
non-LLM comparator), and `always_<rung>` fixed-method baselines.

**Diversity-aware batching.** Greedy max-min selection trading acquisition
score against separation, because the top-k by acquisition in a library tends
to be k near-identical analogues.

**The LLM planner, made testable.** The tool menu is now rendered from the live
registry rather than hard-coded in the prompt — the claim the README already
made. Prompts and replies are cached to disk, so campaigns replay exactly and
for free, which is what lets the LLM planner be benchmarked at all. A
`state_mode` switch corrupts or withholds the campaign state for the ablation.

**A human checkpoint.** Reviewers may approve, veto or reorder a batch before
any budget is spent; every override is logged with a reason and vetoed
compounds are not proposed again. The rule-based reviewer uses RDKit's PAINS
alerts.

**Checkpoint and resume for screening campaigns**, with a test asserting a
campaign split across wall-time slots is identical to an uninterrupted one, and
refusal to resume into a different configuration. `slurm/array_campaign.sbatch`
runs it as an array job.

**What the experiments found.** Method selection returned a clean negative at
its default operating point: committing to docking beat every adaptive strategy
on all twelve landscapes, including the seven where co-folding is the more
accurate model. The follow-up (`cost_sensitivity.py`) explains it and partly
reverses it — recall of a top-k shortlist rewards coverage, and an eight-times
pricier method measures an eighth as many compounds, so accuracy cannot get a
vote until the budget is large enough to cover the shortlist. Past that point
the winner flips to co-folding in five of eight settings. A side finding worth
keeping: a noisy evaluator's recall *decreases* as its budget grows, because
every extra measurement is another chance for a mediocre compound to draw a
lucky reading and displace a real hit.

**Four experiments that can fail.** Method selection against the best fixed
method per target; whether the LLM planner is actually reading the state;
whether diversity batching helps; and whether the expensive method can ever pay
for itself. All paired by seed, with Wilcoxon tests and
bootstrap confidence intervals.

**A 3D viewer** with a rigid-body docking engine that runs in the browser —
Vina-style terms on precomputed grids, searched by coarse scan plus annealing
and local descent — validated by redocking the imatinib crystal pose in ABL1
(about 0.3 Å in eight of ten seeds, a secondary pocket in the other two).

**Packaging and CI.** `pyproject.toml`, GitHub Actions running lint and both
test suites on 3.10 and 3.12, and `ensemble_mlp` for fingerprint-scale
features. Tests grew from 18 to 39.

### Three bugs worth recording

Each would have produced plausible-looking nonsense, and each now has a
regression test.

- **Recall rewarded measuring, not recognising.** A compound counted as found
  if a confirming evaluator had touched it, regardless of what the measurement
  said — so blind measurement scored well and evaluator accuracy barely
  mattered. Recall is now computed over the shortlist the campaign would
  actually hand over.
- **Cheap triage destroyed the pool it was triaging for.** Candidate proposal
  excluded anything already measured at any fidelity, so every compound a
  retrieval pass ranked became permanently ineligible for the docking run it
  was ranked for. Exclusion is now per fidelity.
- **Per-target fidelities moved between processes.** They were keyed on
  Python's `hash()` of a string, which is salted per process. Now hashlib.

Also: the bandit's first reward function rewarded improvement per unit cost,
which a near-free method wins trivially, so it learned to spend whole campaigns
on a rung that cannot confirm anything. The reward is now progress in the best
*confirmed* value per unit cost.

## 0.2.0

Turned a single-problem demo into a reusable framework, and added the evidence
to judge whether its planning actually helps.

**Pluggable objectives.** The experiment is now behind an `Objective` interface
(`var_names`, `bounds`, `evaluate`, optional `is_feasible`). Implementing those
is the entire integration surface — every planner, surrogate, acquisition
function and report works against a new problem unchanged. See
`examples/custom_objective.py`.

**More to compare on.** Added the standard optimisation benchmarks — Branin,
Hartmann6, Ackley, Rastrigin — alongside the original concrete-mix objective, so
a planner is judged across landscapes of different character rather than on one
hand-made problem.

**A real tool registry.** Any callable registers as a tool with a description and
parameter schema; the campaign performs all its work through it. Every
invocation is logged with duration and success, so the record shows what the
agent actually ran, not just what it decided.

**Planner ladder.** Unified `random`, `classical_bo` (GP + Expected Improvement,
fixed), `heuristic` (adaptive schedule) and `llm` (Claude plans each round)
behind one interface, so they are directly comparable. LLM output is clamped
into the legal range and falls back to the heuristic on any failure.

**Provenance and resumability.** Each run writes a manifest — config hash, seed,
library versions, git commit — and checkpoints after every round, including both
random generators' internal state. An interrupted campaign resumes bit-exactly;
there is a test asserting a resumed run equals an uninterrupted one.
`stop_after_rounds` lets a long campaign run in chunks under a wall-time limit.

**Benchmark harness with statistics.** Runs every planner against every objective
across many seeds. Paired by seed (all planners share an initial design), scored
with the sign-safe *gap closed* metric, and compared with a Wilcoxon signed-rank
test. Reports sample efficiency, not just the final value.

**Tests** grew from 6 to 18, covering determinism, resume equivalence, LLM output
clamping, tool-call logging and the paired-design property of the benchmark.

**Finding.** Running the new harness at 20 seeds instead of 10 dissolved the
adaptive planner's apparent advantage over classical Bayesian optimisation
(+0.165 → +0.047 gap closed on the concrete objective; p = 0.445). Both
model-based planners still beat random search decisively. The headline claim in
0.1.0 — that the agent beat its baseline — was true only against random search,
and the stronger reading would have been an artefact of too few seeds.

## 0.1.0

Initial release: an LLM/heuristic agent orchestrating surrogate models,
uncertainty and acquisition functions to choose which experiments to run next on
a concrete-mix objective, with per-round rationales and a convergence report.

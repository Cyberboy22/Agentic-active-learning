# The same question, asked at the cost ratio the literature measured

`method_selection.py` run twice over 12 landscapes x 5 strategies x 6 paired seeds,
changing nothing but the evaluator ladder.

| rung | synthetic | literature | what the literature measured |
|---|---:|---:|---|
| `retrieval` | 0.002 | 0.002 | DrugCLIP: pre-encode once, then a matrix multiply |
| `ml_score` | 0.05 | 0.01 | PyRMD2Dock: 672 classifiers over ~46M compounds |
| `docking` | 1.0 | 1.0 | EXSCALATE: 2.2k ligands/sec/node |
| `cofolding` | 8.0 | **68.0** | Boltz-2: ~74-100 s/ligand on one GPU |
| `assay` | 400 | 2000 | PyRMD2Dock CD28: 150 purchased, 12 hits |

## Mean recall of the true top-50

| strategy | synthetic | literature | change |
|---|---:|---:|---:|
| `always_docking` | 0.504 | 0.467 | -0.038 |
| `cascade` | 0.379 | 0.381 | +0.002 |
| `always_cofolding` | 0.073 | 0.014 | -0.058 |
| `bandit` | 0.059 | 0.047 | -0.013 |
| `always_ml_score` | 0.010 | 0.010 | +0.000 |

## Does the answer change?

- **synthetic**: 1 distinct best-fixed-method across 12 targets (always_docking); adaptive strategies beat the best fixed method on 0 of 24 target x strategy comparisons at p < 0.05.
- **literature**: 1 distinct best-fixed-method across 12 targets (always_docking); adaptive strategies beat the best fixed method on 0 of 24 target x strategy comparisons at p < 0.05.

## Reading

**The negative survives, and it strengthens.** At the measured cost ratio co-folding collapses from 0.073 to 0.014 -- at 68 docking runs a compound it can barely measure anything inside the budget, so a metric built on covering a shortlist has nothing to score. One fixed method is still best on every landscape, so the orchestration layer is still unnecessary *here*, and re-pricing it honestly made that more true rather than less.

That is worth stating plainly because the recalibration was done hoping for the opposite. The README's own hedge was that the cost model might be wrong in the direction that would rescue the premise. It was wrong in the other direction.

**What it actually changes is where the question lives.** `cascade` is almost unmoved (0.379 -> 0.381) because it spends most of its budget on docking either way. So the live question is no longer 'which method for this target' -- at these prices the answer is docking, everywhere, and that is settled. It is whether an expensive method can earn its place on a *small, focused batch late in a campaign*, which is the regime the 2026 benchmarks say co-folding is actually good in, and which the phase-dependent fidelity in the literature ladder exists to make testable. That experiment is not run here.

Both ladders are in `src/cost_models.py` with sources on every rung. `synthetic` is byte-identical to the original and there is a test asserting it, so the earlier numbers still reproduce.
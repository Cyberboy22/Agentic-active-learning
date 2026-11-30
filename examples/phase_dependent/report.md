# Can an expensive method earn its place late in a campaign?

4 landscapes x 4 strategies x 2 GPU:CPU price ratios x 6 paired seeds. Budget 2000, library ~1200, k=25, literature-calibrated ladder. The switch happens once 65% of the budget is spent.

Recall is tie-aware. Every strategy runs through identical code; the only differences are which rung is chosen when, and whether the ladder's fidelity slopes are active.

## GPU:CPU price ratio 1 (co-folding = 17 docking runs)

| strategy | recall | confirmed | co-folded compounds | co-folding share of spend | late-batch homogeneity |
|---|---:|---:|---:|---:|---:|
| `all_docking` | 0.568 | 1000 | 0.0 | 0.00 | 0.481 |
| `all_cofolding` | 0.033 | 58 | 58.0 | 1.00 | 0.379 |
| `switch_late` | 0.570 | 680 | 20.0 | 0.34 | 0.459 |
| `switch_late_flat` | 0.545 | 680 | 20.0 | 0.34 | 0.463 |

Control first -- `switch_late` against `switch_late_flat`, the identical strategy with the fidelity slopes switched off: **+0.025** (won 13/24, p = 0.273).

The slopes are carrying part of the result -- and they are the modelled, uncited part of the ladder. So this much of the gain below rests on a modelling choice, and should be read as the hypothesis the ladder encodes rather than as evidence for it.

Result -- `switch_late` against `all_docking`: **+0.002** (won 1/24, p = 0.317).

**No.** Switching late does not beat docking throughout (+0.002, p = 0.317). Even where the expensive method is at its strongest and the batch is as focused as the campaign can make it, the compounds it cannot afford to measure outweigh the accuracy it buys.

## GPU:CPU price ratio 4 (co-folding = 68 docking runs)

| strategy | recall | confirmed | co-folded compounds | co-folding share of spend | late-batch homogeneity |
|---|---:|---:|---:|---:|---:|
| `all_docking` | 0.538 | 1000 | 0.0 | 0.00 | 0.473 |
| `all_cofolding` | 0.007 | 14 | 14.0 | 1.00 | 0.122 |
| `switch_late` | 0.547 | 665 | 5.0 | 0.34 | 0.455 |
| `switch_late_flat` | 0.523 | 665 | 5.0 | 0.34 | 0.474 |

Control first -- `switch_late` against `switch_late_flat`, the identical strategy with the fidelity slopes switched off: **+0.023** (won 12/24, p = 0.293).

The slopes are carrying part of the result -- and they are the modelled, uncited part of the ladder. So this much of the gain below rests on a modelling choice, and should be read as the hypothesis the ladder encodes rather than as evidence for it.

Result -- `switch_late` against `all_docking`: **+0.008** (won 5/24, p = 0.0384).

**Statistically yes, practically no.** The difference is +0.008 with p = 0.0384 -- significant, and far below the 0.01 recall this report treats as material. It won only 5 of 24 paired runs; the rest are ties, which is what lets a signed-rank test find significance in an effect this small. Nobody would change how they spend a budget for 0.008 recall. Reported as a null.

## Per landscape

| target | price | `all_docking` | `all_cofolding` | `switch_late` | `switch_late_flat` |
|---|---:|---:|---:|---:|---:|
| egfr#0 | 1 | 0.567 | 0.033 | 0.567 | 0.547 |
| egfr#1 | 1 | 0.627 | 0.033 | 0.627 | 0.587 |
| egfr#2 | 1 | 0.593 | 0.033 | 0.593 | 0.553 |
| egfr#3 | 1 | 0.487 | 0.033 | 0.493 | 0.493 |
| egfr#0 | 4 | 0.447 | 0.007 | 0.467 | 0.447 |
| egfr#1 | 4 | 0.580 | 0.007 | 0.587 | 0.580 |
| egfr#2 | 4 | 0.513 | 0.007 | 0.520 | 0.493 |
| egfr#3 | 4 | 0.613 | 0.007 | 0.613 | 0.573 |

---

**What this rests on.** Costs in the literature ladder are measured and cited. The fidelity *slopes* are not: nobody has published accuracy as a function of batch homogeneity, and they interpolate between endpoints measured on different benchmarks. That is why `switch_late_flat` exists and why it is reported before the headline rather than after it.
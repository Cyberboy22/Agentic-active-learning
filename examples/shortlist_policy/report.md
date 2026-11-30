# Does a posterior shortlist remove the inverted budget curve?

3 landscapes x 3 budgets x 2 shortlist sizes x 6 seeds, planner `always_docking`.
Every policy is scored on the *same* campaigns: no campaign is run twice, so
any difference below is the ranking rule and nothing else.

## Mean recall

| policy | mean recall | mean worst inversion |
|---|---:|---:|
| `raw` (previous rule) | 0.455 | 0.058 |
| `posterior` | 0.486 | 0.056 |
| `posterior_flat` (ablation) | 0.455 | 0.058 |
| `posterior_lcb` | 0.520 | 0.049 |

**Worst inversion** is the largest drop in recall caused by *raising* the budget.
Zero means spending more never made the shortlist worse. That is the property
the raw rule loses and the one this experiment is testing for.

`posterior` beat `raw` on 70 of 108 paired settings, lost on 8, tied on 30 (Wilcoxon p = 1.633e-08).

## Per landscape

| target | k | policy | budget 240 | budget 480 | budget 960 | worst inversion |
|---|---|---|---|---|---|---|
| egfr#0 | 10 | `raw` | 0.433 | 0.383 | 0.483 | 0.050 |
| egfr#0 | 10 | `posterior` | 0.467 | 0.417 | 0.550 | 0.050 |
| egfr#0 | 10 | `posterior_flat` | 0.433 | 0.383 | 0.483 | 0.050 |
| egfr#0 | 10 | `posterior_lcb` | 0.517 | 0.483 | 0.617 | 0.033 |
| egfr#0 | 50 | `raw` | 0.417 | 0.373 | 0.350 | 0.067 |
| egfr#0 | 50 | `posterior` | 0.447 | 0.390 | 0.390 | 0.057 |
| egfr#0 | 50 | `posterior_flat` | 0.417 | 0.373 | 0.350 | 0.067 |
| egfr#0 | 50 | `posterior_lcb` | 0.457 | 0.407 | 0.397 | 0.060 |
| egfr#1 | 10 | `raw` | 0.583 | 0.467 | 0.450 | 0.133 |
| egfr#1 | 10 | `posterior` | 0.617 | 0.483 | 0.483 | 0.133 |
| egfr#1 | 10 | `posterior_flat` | 0.583 | 0.467 | 0.450 | 0.133 |
| egfr#1 | 10 | `posterior_lcb` | 0.633 | 0.550 | 0.533 | 0.100 |
| egfr#1 | 50 | `raw` | 0.403 | 0.413 | 0.390 | 0.023 |
| egfr#1 | 50 | `posterior` | 0.427 | 0.450 | 0.417 | 0.033 |
| egfr#1 | 50 | `posterior_flat` | 0.403 | 0.413 | 0.390 | 0.023 |
| egfr#1 | 50 | `posterior_lcb` | 0.427 | 0.460 | 0.420 | 0.040 |
| egfr#2 | 10 | `raw` | 0.467 | 0.567 | 0.600 | 0.000 |
| egfr#2 | 10 | `posterior` | 0.483 | 0.600 | 0.633 | 0.000 |
| egfr#2 | 10 | `posterior_flat` | 0.467 | 0.567 | 0.600 | 0.000 |
| egfr#2 | 10 | `posterior_lcb` | 0.550 | 0.700 | 0.717 | 0.000 |
| egfr#2 | 50 | `raw` | 0.477 | 0.503 | 0.427 | 0.077 |
| egfr#2 | 50 | `posterior` | 0.507 | 0.530 | 0.467 | 0.063 |
| egfr#2 | 50 | `posterior_flat` | 0.477 | 0.503 | 0.427 | 0.077 |
| egfr#2 | 50 | `posterior_lcb` | 0.503 | 0.527 | 0.463 | 0.063 |

## Reading

**Half the diagnosis holds, and it is the less interesting half.** Ranking by a posterior raised recall from 0.455 to 0.486 -- it beat the raw rule on 70 of 108 paired settings against 8 losses, Wilcoxon p = 1.63e-08, which is about as clean as a result gets here. But it did **not** remove the inverted budget curve: the worst inversion went 0.058 -> 0.056, which is no change.

So the winner's curse is real and the posterior corrects for it, but the correction is not what drives the inversion. Shrinking a lucky reading toward the model only helps if the model is right, and the model is fitted on the same measurements -- at a higher budget it is fitted on *more* mediocre compounds, not better ones. Whatever makes recall fall as the budget rises survives the correction, and naming it is the next piece of work rather than something to claim here.

**The best policy is not the one this experiment was built to test.** `posterior_lcb` scores 0.520 against `posterior`'s 0.486 and `raw`'s 0.455, with the lowest inversion of any policy (0.049). Subtracting a standard deviation before ranking means handing over what is *reliably* good rather than what is probably best -- and a compound with one lucky high reading has a wide posterior, so the penalty falls hardest exactly where the bias lives. That is a better fix for the winner's curse than the posterior mean, and it was not the hypothesis.

The surrogate prior earns its place: `posterior` (0.486) beats the flat-prior ablation (0.455) by +0.032.

Note on scope: this grid uses a single evaluator, so every reading shares one fidelity and `posterior_flat` is a monotone transform of `raw` -- they must score identically, and they do, which is a check on the arithmetic rather than a result. The two separate only once a campaign mixes rungs.

## Does the gain depend on the prior's confidence?

`egfr#0`, budget 960, k=10, 6 seeds. The prior's standard deviation is floored so a model fitted on the measurements cannot overrule them; the default floor is 0.6, chosen so the model's opinion is worth about one docking run.

| prior sd floor | `raw` | `posterior` | `posterior_flat` | `posterior_lcb` |
|---:|---:|---:|---:|---:|
| 0.15 | 0.483 | 0.550 | 0.483 | 0.617 |
| 0.30 | 0.483 | 0.550 | 0.483 | 0.617 |
| 0.60 | 0.483 | 0.550 | 0.483 | 0.617 |
| 1.00 | 0.483 | 0.533 | 0.483 | 0.583 |
| 2.00 | 0.483 | 0.550 | 0.483 | 0.550 |

The posterior's gain over `raw` ranges from +0.050 to +0.067 across the sweep, a spread of 0.017. That is small enough that the result is not an artefact of the floor.
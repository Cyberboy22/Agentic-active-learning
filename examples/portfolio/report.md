# Does choosing which target to screen beat splitting the budget evenly?

2 portfolio sizes x 3 prior correlations x 4 allocators x 6 paired seeds, budget 480, cost model `synthetic`.

Within-target planning is identical for every allocator. The headline metric is
**targets with at least one confirmed hit** -- what a lab with many nominated
targets and one budget actually wants, as against depth on any single one.

## 4 targets, prior correlation 0.0

| allocator | targets_with_a_hit | total hits | best single-target recall | targets touched | vs uniform (p) |
|---|---:|---:|---:|---:|---:|
| `bandit_target` | 4.00 | 55.3 | 0.700 | 4.0 | +0.00 (p=1.000) |
| `greedy_prior` | 1.00 | 25.0 | 1.000 | 1.0 | -3.00 (p=0.031) |
| `hit_seeking` | 4.00 | 54.5 | 0.707 | 4.0 | +0.00 (p=1.000) |
| `uniform` | 4.00 | 53.3 | 0.673 | 4.0 | -- |

## 4 targets, prior correlation 0.5

| allocator | targets_with_a_hit | total hits | best single-target recall | targets touched | vs uniform (p) |
|---|---:|---:|---:|---:|---:|
| `bandit_target` | 4.00 | 55.0 | 0.753 | 4.0 | +0.00 (p=1.000) |
| `greedy_prior` | 1.00 | 25.0 | 1.000 | 1.0 | -3.00 (p=0.031) |
| `hit_seeking` | 4.00 | 54.2 | 0.693 | 4.0 | +0.00 (p=1.000) |
| `uniform` | 4.00 | 53.3 | 0.673 | 4.0 | -- |

## 4 targets, prior correlation 0.9

| allocator | targets_with_a_hit | total hits | best single-target recall | targets touched | vs uniform (p) |
|---|---:|---:|---:|---:|---:|
| `bandit_target` | 4.00 | 52.3 | 0.720 | 4.0 | +0.00 (p=1.000) |
| `greedy_prior` | 1.00 | 25.0 | 1.000 | 1.0 | -3.00 (p=0.031) |
| `hit_seeking` | 4.00 | 53.8 | 0.680 | 4.0 | +0.00 (p=1.000) |
| `uniform` | 4.00 | 53.3 | 0.673 | 4.0 | -- |

## 9 targets, prior correlation 0.0

| allocator | targets_with_a_hit | total hits | best single-target recall | targets touched | vs uniform (p) |
|---|---:|---:|---:|---:|---:|
| `bandit_target` | 8.50 | 54.0 | 0.480 | 9.0 | +0.00 (p=1.000) |
| `greedy_prior` | 1.00 | 25.0 | 1.000 | 1.0 | -7.50 (p=0.031) |
| `hit_seeking` | 9.00 | 52.3 | 0.493 | 9.0 | +0.50 (p=0.250) |
| `uniform` | 8.50 | 56.3 | 0.533 | 9.0 | -- |

## 9 targets, prior correlation 0.5

| allocator | targets_with_a_hit | total hits | best single-target recall | targets touched | vs uniform (p) |
|---|---:|---:|---:|---:|---:|
| `bandit_target` | 8.50 | 54.2 | 0.500 | 9.0 | +0.00 (p=1.000) |
| `greedy_prior` | 1.00 | 25.0 | 1.000 | 1.0 | -7.50 (p=0.031) |
| `hit_seeking` | 9.00 | 52.7 | 0.480 | 9.0 | +0.50 (p=0.250) |
| `uniform` | 8.50 | 56.3 | 0.533 | 9.0 | -- |

## 9 targets, prior correlation 0.9

| allocator | targets_with_a_hit | total hits | best single-target recall | targets touched | vs uniform (p) |
|---|---:|---:|---:|---:|---:|
| `bandit_target` | 8.50 | 54.8 | 0.473 | 9.0 | +0.00 (p=1.000) |
| `greedy_prior` | 1.00 | 25.0 | 1.000 | 1.0 | -7.50 (p=0.031) |
| `hit_seeking` | 9.00 | 52.3 | 0.427 | 9.0 | +0.50 (p=0.250) |
| `uniform` | 8.50 | 56.3 | 0.533 | 9.0 | -- |

## Reading

**No adaptive allocator beat an even split at any setting tested.** 3 of 18 comparisons came out positive on the mean but none survived a signed-rank test. On this benchmark the portfolio layer is not earning its place: spreading the budget evenly across every nominated target is the right default, and the honest recommendation to a lab is to do that rather than to build an allocator.

The closest thing to a win is `hit_seeking` at 9 targets, prior correlation 0.0: +0.50 targets with a hit, p = 0.250. That is the direction the premise predicts and it is not significant at six seeds. The place to look if this is worth pursuing is more targets per unit of budget, because that is the only regime where an even split starts to run out of rounds -- and it is the regime a real nomination pipeline is actually in, with a shortlist of hundreds rather than nine.

**The sharper result is about the policy a nomination pipeline already implements.** `greedy_prior` -- take the ranking at face value and screen the top target -- comes out -5.25 targets with a hit against an even split, averaged over every setting. It is the worst policy tested by a wide margin, and it stays the worst at prior correlation 0.9 (-5.25), where the ranking is nearly an oracle. Accuracy is not the problem. The objective is: a budget spent entirely on the best target finds hits on one target, and a lab holding a list of candidates wanted to know about more than one. `greedy_prior` wins the metric it is optimising -- it has the best single-target recall in every block -- and loses the one that was asked for.

That is worth separating from the headline, because it is actionable without any allocator at all: if the goal is coverage across nominated targets, a nomination ranking should not be used as a spending policy even when it is good. Pick how many targets to cover first, then let the ranking choose which ones.

Every prior here is synthetic, generated with a stated correlation to the target's true yield. Nothing in this experiment is a claim about any protein, and the within-target campaign is identical across allocators so that a difference cannot come from anywhere but the allocation.
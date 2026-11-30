# Screening strategy benchmark

12 targets x 5 strategies x 6 paired seeds. Metric: **recall** (recall of the true top-k at the cost budget).

## Per target

| strategy | cdk2#0 | cdk2#1 | cdk2#2 | cdk2#3 | cmet#0 | cmet#1 | cmet#2 | cmet#3 | egfr#0 | egfr#1 | egfr#2 | egfr#3 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `always_cofolding` | 0.087 ± 0.090 | 0.100 ± 0.073 | 0.053 ± 0.047 | 0.073 ± 0.060 | 0.080 ± 0.060 | 0.097 ± 0.098 | 0.097 ± 0.090 | 0.027 ± 0.032 | 0.040 ± 0.046 | 0.037 ± 0.056 | 0.073 ± 0.062 | 0.110 ± 0.053 | **0.073** |
| `always_docking` | 0.450 ± 0.054 | 0.683 ± 0.021 | 0.467 ± 0.043 | 0.613 ± 0.032 | 0.320 ± 0.157 | 0.577 ± 0.112 | 0.683 ± 0.037 | 0.280 ± 0.075 | 0.453 ± 0.056 | 0.363 ± 0.155 | 0.507 ± 0.060 | 0.657 ± 0.045 | **0.504** |
| `always_ml_score` | 0.010 ± 0.015 | 0.010 ± 0.015 | 0.003 ± 0.007 | 0.007 ± 0.009 | 0.017 ± 0.021 | 0.017 ± 0.021 | 0.017 ± 0.021 | 0.007 ± 0.009 | 0.007 ± 0.009 | 0.007 ± 0.009 | 0.007 ± 0.009 | 0.010 ± 0.010 | **0.010** |
| `bandit` | 0.057 ± 0.053 | 0.063 ± 0.056 | 0.023 ± 0.044 | 0.063 ± 0.069 | 0.083 ± 0.100 | 0.107 ± 0.088 | 0.090 ± 0.067 | 0.017 ± 0.021 | 0.037 ± 0.065 | 0.047 ± 0.049 | 0.043 ± 0.047 | 0.080 ± 0.080 | **0.059** |
| `cascade` | 0.363 ± 0.029 | 0.420 ± 0.064 | 0.287 ± 0.044 | 0.443 ± 0.029 | 0.310 ± 0.051 | 0.413 ± 0.058 | 0.507 ± 0.044 | 0.213 ± 0.055 | 0.333 ± 0.055 | 0.360 ± 0.076 | 0.350 ± 0.081 | 0.550 ± 0.044 | **0.379** |

## Does choosing the method per target beat committing to one?

The project's premise is that no single method generalises. If that is true, an adaptive strategy should beat the *best fixed method on each target* — and crucially, the best fixed method should not be the same one every time. If one method wins everywhere, the orchestration layer is unnecessary and this table is the honest place to find that out.

| target | best fixed method | its recall | cascade Δ (p) | bandit Δ (p) |
|---|---|---|---|---|
| cdk2#0 | `always_docking` | 0.450 | -0.087 (p=0.062) | **-0.393** (p=0.031) |
| cdk2#1 | `always_docking` | 0.683 | **-0.263** (p=0.031) | **-0.620** (p=0.031) |
| cdk2#2 | `always_docking` | 0.467 | **-0.180** (p=0.031) | **-0.443** (p=0.031) |
| cdk2#3 | `always_docking` | 0.613 | **-0.170** (p=0.031) | **-0.550** (p=0.031) |
| cmet#0 | `always_docking` | 0.320 | -0.010 (p=0.812) | **-0.237** (p=0.031) |
| cmet#1 | `always_docking` | 0.577 | -0.163 (p=0.062) | **-0.470** (p=0.031) |
| cmet#2 | `always_docking` | 0.683 | **-0.177** (p=0.031) | **-0.593** (p=0.031) |
| cmet#3 | `always_docking` | 0.280 | -0.067 (p=0.156) | **-0.263** (p=0.031) |
| egfr#0 | `always_docking` | 0.453 | -0.120 (p=0.062) | **-0.417** (p=0.031) |
| egfr#1 | `always_docking` | 0.363 | -0.003 (p=0.594) | -0.317 (p=0.062) |
| egfr#2 | `always_docking` | 0.507 | **-0.157** (p=0.031) | **-0.463** (p=0.031) |
| egfr#3 | `always_docking` | 0.657 | -0.107 (p=0.062) | **-0.577** (p=0.031) |

**Best fixed method differs across targets: no** (1 distinct winner(s) across 12 targets). On these targets one fixed method was best everywhere. That is evidence *against* needing an orchestration layer here, and it should be reported as such rather than explained away.

Δ is the paired mean difference against the best fixed method, with a Wilcoxon signed-rank p-value. Bold marks p < 0.05. With 6 seeds these intervals are wide; treat anything above p = 0.05 as 'not shown', not as 'slightly worse'.

# Screening strategy benchmark

12 targets x 5 strategies x 6 paired seeds. Metric: **recall** (recall of the true top-k at the cost budget).

## Per target

| strategy | cdk2#0 | cdk2#1 | cdk2#2 | cdk2#3 | cmet#0 | cmet#1 | cmet#2 | cmet#3 | egfr#0 | egfr#1 | egfr#2 | egfr#3 | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `always_cofolding` | 0.017 ± 0.021 | 0.010 ± 0.015 | 0.010 ± 0.015 | 0.010 ± 0.015 | 0.020 ± 0.023 | 0.020 ± 0.023 | 0.017 ± 0.021 | 0.017 ± 0.014 | 0.010 ± 0.010 | 0.010 ± 0.010 | 0.017 ± 0.018 | 0.017 ± 0.014 | **0.014** |
| `always_docking` | 0.407 ± 0.076 | 0.493 ± 0.058 | 0.473 ± 0.041 | 0.400 ± 0.147 | 0.450 ± 0.202 | 0.490 ± 0.119 | 0.550 ± 0.124 | 0.370 ± 0.068 | 0.410 ± 0.134 | 0.490 ± 0.019 | 0.503 ± 0.100 | 0.563 ± 0.065 | **0.467** |
| `always_ml_score` | 0.010 ± 0.015 | 0.010 ± 0.015 | 0.003 ± 0.007 | 0.007 ± 0.009 | 0.017 ± 0.021 | 0.017 ± 0.021 | 0.017 ± 0.021 | 0.007 ± 0.009 | 0.007 ± 0.009 | 0.007 ± 0.009 | 0.007 ± 0.009 | 0.010 ± 0.010 | **0.010** |
| `bandit` | 0.020 ± 0.031 | 0.050 ± 0.060 | 0.043 ± 0.073 | 0.037 ± 0.031 | 0.050 ± 0.059 | 0.117 ± 0.098 | 0.107 ± 0.091 | 0.013 ± 0.009 | 0.050 ± 0.062 | 0.033 ± 0.032 | 0.020 ± 0.023 | 0.020 ± 0.020 | **0.047** |
| `cascade` | 0.317 ± 0.084 | 0.247 ± 0.057 | 0.343 ± 0.041 | 0.327 ± 0.038 | 0.380 ± 0.040 | 0.403 ± 0.042 | 0.413 ± 0.055 | 0.200 ± 0.081 | 0.433 ± 0.041 | 0.487 ± 0.022 | 0.467 ± 0.044 | 0.553 ± 0.019 | **0.381** |

## Does choosing the method per target beat committing to one?

The project's premise is that no single method generalises. If that is true, an adaptive strategy should beat the *best fixed method on each target* — and crucially, the best fixed method should not be the same one every time. If one method wins everywhere, the orchestration layer is unnecessary and this table is the honest place to find that out.

| target | best fixed method | its recall | cascade Δ (p) | bandit Δ (p) |
|---|---|---|---|---|
| cdk2#0 | `always_docking` | 0.407 | **-0.090** (p=0.031) | **-0.387** (p=0.031) |
| cdk2#1 | `always_docking` | 0.493 | **-0.247** (p=0.031) | **-0.443** (p=0.031) |
| cdk2#2 | `always_docking` | 0.473 | **-0.130** (p=0.031) | **-0.430** (p=0.031) |
| cdk2#3 | `always_docking` | 0.400 | -0.073 (p=0.406) | **-0.363** (p=0.031) |
| cmet#0 | `always_docking` | 0.450 | -0.070 (p=0.406) | -0.400 (p=0.062) |
| cmet#1 | `always_docking` | 0.490 | -0.087 (p=0.219) | **-0.373** (p=0.031) |
| cmet#2 | `always_docking` | 0.550 | -0.137 (p=0.062) | **-0.443** (p=0.031) |
| cmet#3 | `always_docking` | 0.370 | **-0.170** (p=0.031) | **-0.357** (p=0.031) |
| egfr#0 | `always_docking` | 0.410 | +0.023 (p=1.000) | **-0.360** (p=0.031) |
| egfr#1 | `always_docking` | 0.490 | -0.003 (p=1.000) | **-0.457** (p=0.031) |
| egfr#2 | `always_docking` | 0.503 | -0.037 (p=0.438) | **-0.483** (p=0.031) |
| egfr#3 | `always_docking` | 0.563 | -0.010 (p=0.688) | **-0.543** (p=0.031) |

**Best fixed method differs across targets: no** (1 distinct winner(s) across 12 targets). On these targets one fixed method was best everywhere. That is evidence *against* needing an orchestration layer here, and it should be reported as such rather than explained away.

Δ is the paired mean difference against the best fixed method, with a Wilcoxon signed-rank p-value. Bold marks p < 0.05. With 6 seeds these intervals are wide; treat anything above p = 0.05 as 'not shown', not as 'slightly worse'.

"""Is the simulator's model of measurement right?

`evaluators.py` models every method as a noisy view of one shared truth:

    y = rho * z + sqrt(1 - rho^2) * noise

Everything in this repository rests on that. It says a cheap method is a
*blurrier copy* of an expensive one -- that two methods cannot be right about
different compounds, only vaguer about all of them. Under it, buying many cheap
measurements almost has to beat buying few expensive ones, because the cheap
method sees the same signal through more haze. Which is, in fact, what every
method-selection experiment here concluded.

That makes the conclusion suspect. If real methods disagree *systematically* --
if a scoring function with a stronger hydrophobic term is reliably more
generous to greasy molecules, rather than randomly wrong about everything --
then the model is not a simplification of the world, it is a different world,
and the negative results belong to it rather than to screening.

The decisive test
-----------------
Regress one method's score on the other's, and then try to predict what is left
over **from the molecule**.

* If the disagreement is independent noise, nothing about a molecule can
  predict it. Held-out R^2 sits at zero, and the shared-truth model stands.
* If the disagreement is systematic, molecular features predict it, held-out
  R^2 is clearly positive, and the model is wrong.

Held-out is doing real work there. In-sample R^2 is positive for pure noise
given enough features; the question is whether the structure generalises.
"""

from __future__ import annotations

import numpy as np

#: Held-out R^2 above this counts as systematic. Set where it is because a
#: cross-validated R^2 on genuinely independent noise fluctuates around zero
#: and can reach a few hundredths by chance; 0.10 is comfortably outside that
#: and well below anything a real structural bias produces.
SYSTEMATIC_R2 = 0.10


def _cv_r2(X: np.ndarray, y: np.ndarray, seed: int = 0, folds: int = 5) -> float:
    """Cross-validated R^2 of predicting y from X, clipped at zero.

    Clipped because a negative R^2 means "worse than predicting the mean",
    which for this question is the same statement as "no signal", and a
    negative number invites over-reading.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_predict

    if len(y) < 40 or float(np.std(y)) < 1e-12:
        return 0.0
    model = RandomForestRegressor(n_estimators=120, min_samples_leaf=5,
                                  random_state=seed, n_jobs=-1)
    pred = cross_val_predict(model, X, y, cv=folds)
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return max(0.0, 1.0 - ss_res / max(ss_tot, 1e-12))


def analyse_disagreement(a, b, features, *, k: int = 25, seed: int = 0) -> dict:
    """Compare two methods' scores over the same compounds.

    `a`, `b`: one score per compound, same order, higher is better.
    `features`: one row per compound, whatever describes the molecule.
    """
    from scipy import stats

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    X = np.asarray(features, dtype=float)
    if not (len(a) == len(b) == len(X)):
        raise ValueError(f"length mismatch: {len(a)}, {len(b)}, {len(X)}")

    finite = np.isfinite(a) & np.isfinite(b)
    a, b, X = a[finite], b[finite], X[finite]
    n = len(a)

    pearson = float(np.corrcoef(a, b)[0, 1]) if n > 2 and a.std() and b.std() else 1.0
    spearman = float(stats.spearmanr(a, b).statistic) if n > 2 else 1.0

    kk = min(k, n)
    top_a = set(np.argsort(-a)[:kk].tolist())
    top_b = set(np.argsort(-b)[:kk].tolist())
    overlap = len(top_a & top_b) / max(kk, 1)

    # The residual of b after the best linear account of it by a. Under the
    # shared-truth model this is pure noise by construction.
    if a.std() > 1e-12:
        slope, intercept = np.polyfit(a, b, 1)
        residual = b - (slope * a + intercept)
    else:
        slope, intercept, residual = 0.0, float(b.mean()), b - b.mean()

    residual_r2 = _cv_r2(X, residual, seed=seed)
    systematic = residual_r2 > SYSTEMATIC_R2

    # Does the residual look Gaussian and homoscedastic, as the model requires?
    normality_p = float(stats.shapiro(residual[:5000]).pvalue) if 3 <= n else 1.0
    fitted = slope * a + intercept
    if n > 20 and fitted.std() > 1e-12:
        lo, hi = fitted <= np.median(fitted), fitted > np.median(fitted)
        var_ratio = float(np.var(residual[hi]) / max(np.var(residual[lo]), 1e-12))
    else:
        var_ratio = 1.0

    if systematic:
        verdict = (
            f"The disagreement between these two methods is systematic, not noise. "
            f"Molecular features predict the residual with a held-out R^2 of "
            f"{residual_r2:.3f}, meaning the methods are reliably wrong about "
            f"*different compounds* rather than equally vague about all of them. "
            f"The shared-truth model in evaluators.py does not describe this, and "
            f"results that depend on it have to be read as results about that model."
        )
    else:
        verdict = (
            f"The disagreement is consistent with independent noise around a shared "
            f"signal: molecular features predict the residual with a held-out R^2 of "
            f"{residual_r2:.3f}, which is no better than predicting its mean. On this "
            f"evidence the model in evaluators.py is an adequate description of how "
            f"these two methods differ."
        )

    return {
        "n": int(n),
        "pearson": pearson,
        "spearman": spearman,
        "top_k_overlap": overlap,
        "k": kk,
        "slope": float(slope),
        "residual_r2": residual_r2,
        "systematic": bool(systematic),
        "residual_normality_p": normality_p,
        "residual_variance_ratio": var_ratio,
        "threshold": SYSTEMATIC_R2,
        "verdict": verdict,
    }


def implied_fidelities(pearson_ab: float, pearson_ref_a: float | None = None,
                       pearson_ref_b: float | None = None) -> dict:
    """What fidelities `evaluators.py` would need to reproduce an observed correlation.

    Under the shared-truth model, corr(a, b) = rho_a * rho_b. With only the two
    methods there is one equation and two unknowns, so the symmetric solution
    is reported; a third reference method pins both.
    """
    out = {"corr_ab": pearson_ab, "symmetric_rho": float(np.sqrt(max(pearson_ab, 0.0)))}
    if pearson_ref_a is not None and pearson_ref_b is not None and pearson_ab > 1e-9:
        # rho_a^2 = corr(a,ref) * corr(a,b) / corr(b,ref)
        with np.errstate(all="ignore"):
            ra = np.sqrt(max(pearson_ref_a * pearson_ab / max(pearson_ref_b, 1e-9), 0.0))
            rb = np.sqrt(max(pearson_ref_b * pearson_ab / max(pearson_ref_a, 1e-9), 0.0))
        out["rho_a"], out["rho_b"] = float(min(ra, 1.0)), float(min(rb, 1.0))
    return out

"""How a campaign decides which compounds to actually hand over.

A campaign ends by putting *k* compounds in front of a chemist. Until now this
framework chose them the obvious way: rank by the best confirmed measurement and
take the top k. That rule has a defect which this repository already measured
and did not fix.

The defect
----------
On ``egfr#1`` at k=10, recall of the true top-10 **fell from 0.633 to 0.367**
when the docking budget was quadrupled. Four times as many compounds measured,
a worse shortlist. That is not noise, it is selection bias -- the winner's curse.
With a noisy estimator, every additional compound measured is another chance for
a mediocre one to draw a lucky high reading and displace a genuine hit. Rank by
raw measurements and the top of the list fills with whatever got lucky, and it
fills *faster* the more you measure.

The fix
-------
Rank by a posterior over the true value instead of by the measurement. Writing
everything in standardised units, an evaluator of fidelity ``rho`` reports

    y | z  ~  N(rho * z, 1 - rho^2)

which, read as evidence about ``z``, is a Gaussian observation of mean ``y/rho``
and precision ``rho^2 / (1 - rho^2)``. So a low-fidelity reading carries little
weight and an assay carries almost all of it, automatically and with no tuning
constant. Combine every measurement a compound has with a prior from the
surrogate and the posterior mean is

    (m/s^2 + sum_j rho_j y_j / v_j) / (1/s^2 + sum_j rho_j^2 / v_j),
    v_j = 1 - rho_j^2

A lucky high reading on a compound the model thinks is ordinary gets pulled back
toward the model. A high reading on a compound the model also likes stays where
it is. That is exactly the correction the inverted budget curve calls for, and
it costs nothing extra to compute: it reuses measurements the campaign already
paid for.

Four policies, so the claim can be taken apart
----------------------------------------------
======================  ====================================================
``raw``                 the previous rule: best confirmed measurement. The
                        baseline any new policy has to beat.
``posterior``           surrogate prior + all measurements. The proposal.
``posterior_lcb``       posterior mean minus ``lam`` posterior standard
                        deviations: hand over what is *reliably* good rather
                        than what is probably best.
``posterior_flat``      the ablation that matters. Same arithmetic with a flat
                        N(0,1) prior and no surrogate, which reduces to
                        shrinking each reading by its own fidelity. If this
                        captures most of the gain then the model is decoration
                        and the whole effect is fidelity weighting -- worth
                        knowing before claiming the surrogate earned its place.
======================  ====================================================

What has not changed
--------------------
Only compounds measured by a *confirming* evaluator are eligible for the
shortlist. A cheap ranking pass still cannot put a compound in front of a
chemist. Cheap passes do, however, contribute evidence to the posterior of a
compound that was confirmed, which is the correct use of them: they are
information, just not proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Fidelity is clipped below 1 so an assay contributes large but finite
#: precision. rho = 1 means v = 0 means division by zero; an assay should
#: dominate the posterior, not break it.
_MAX_RHO = 1.0 - 1e-6
_MIN_RHO = 1e-6

#: Floor on the prior's standard deviation, in standardised units.
#:
#: This is the one knob in the module and it decides what "posterior" even
#: means, so it is set by arithmetic rather than taste. A surrogate reports its
#: own spread, and that spread understates how wrong the model can be off its
#: training distribution -- so it needs a floor. The question is where.
#:
#: An observation of fidelity rho carries precision rho^2/(1-rho^2), which for
#: a docking-class rung (rho ~ 0.85) is 2.6, an equivalent standard deviation
#: of 0.62. Setting the floor near that says: *the model's opinion about a
#: compound is worth about one docking run*. That is a defensible claim.
#:
#: The first version of this floored at 0.15, which is precision 44 -- about
#: seventeen docking runs. At that setting the prior swamps the evidence and
#: "ranking by the posterior" is very nearly "ranking by the surrogate", which
#: is a different and much weaker claim than the one this module makes. The
#: effect of the floor is swept in `experiments/shortlist_policy.py --sweep-prior`
#: rather than asserted, because a result that only holds at one value of a
#: free parameter is a result about the parameter.
PRIOR_SD_FLOOR = 0.6

POLICIES = ("raw", "posterior", "posterior_flat", "posterior_lcb")


@dataclass
class CompoundPosterior:
    """What the campaign believes about one compound, and why."""

    index: int
    posterior_mean: float
    posterior_std: float
    raw_value: float
    raw_fidelity: float
    prior_mean: float
    n_observations: int
    confirmed: bool

    @property
    def shrinkage(self) -> float:
        """How far the posterior moved the raw reading, in raw units.

        Negative means the posterior pulled the compound *down* -- the signature
        of a lucky reading being corrected, and the thing the inverted budget
        curve is made of.
        """
        return self.posterior_mean - self.raw_value

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "posterior_mean": round(self.posterior_mean, 4),
            "posterior_std": round(self.posterior_std, 4),
            "raw_value": round(self.raw_value, 4),
            "raw_fidelity": round(self.raw_fidelity, 4),
            "prior_mean": round(self.prior_mean, 4),
            "shrinkage": round(self.shrinkage, 4),
            "n_observations": self.n_observations,
            "confirmed": self.confirmed,
        }


@dataclass
class ShortlistResult:
    """A shortlist plus enough detail to argue about it."""

    policy: str
    indices: list[int]
    posteriors: dict[int, CompoundPosterior] = field(default_factory=dict)
    prior_source: str = "none"

    def as_dict(self) -> dict:
        return {
            "policy": self.policy,
            "indices": list(self.indices),
            "prior_source": self.prior_source,
            "detail": [self.posteriors[i].as_dict() for i in self.indices
                       if i in self.posteriors],
        }


def _rho(fidelity: float) -> float:
    return float(np.clip(fidelity, _MIN_RHO, _MAX_RHO))


def _precision(rho: float) -> float:
    """Precision about z carried by one observation of fidelity rho."""
    return rho * rho / max(1.0 - rho * rho, 1e-12)


def unbiased_z_estimates(oracle) -> dict[int, tuple[float, float]]:
    """Per compound: a fidelity-corrected estimate of the standardised truth.

    ``{index: (z_hat, precision)}``. Each observation ``y_j`` is an observation
    of ``z`` with mean ``y_j / rho_j`` and precision ``rho_j^2 / (1 - rho_j^2)``;
    pooling them by precision gives one unbiased estimate per compound.

    This is also the right training target for the prior model. The surrogate in
    the campaign loop is fitted on raw measurements, which are shrunk toward the
    library mean by whatever measured them -- so it learns a blend of several
    different scales. Fitting the prior on these corrected values instead makes
    it a predictor of the truth, which is what a prior over the truth has to be.
    """
    mu, sigma = oracle_scale(oracle)
    pooled: dict[int, tuple[float, float]] = {}
    for o in oracle.observations:
        rho = _rho(o.fidelity)
        tau = _precision(rho)
        z_obs = ((float(o.value) - mu) / sigma) / rho
        if o.index in pooled:
            z_prev, tau_prev = pooled[o.index]
            tau_new = tau_prev + tau
            z_new = (z_prev * tau_prev + z_obs * tau) / max(tau_new, 1e-12)
            pooled[o.index] = (z_new, tau_new)
        else:
            pooled[o.index] = (z_obs, tau)
    return pooled


def oracle_scale(oracle) -> tuple[float, float]:
    """The (mean, sd) the oracle standardises with.

    Read through accessors where they exist so this does not depend on a private
    attribute that could move.
    """
    mu = getattr(oracle, "value_mean", None)
    sigma = getattr(oracle, "value_sd", None)
    if mu is None or sigma is None:
        mu, sigma = oracle._mu, oracle._sigma
    return float(mu), float(sigma or 1.0)


def fit_prior(oracle, objective, surrogate_kind: str = "random_forest",
              seed: int = 0, prior_sd_floor: float = PRIOR_SD_FLOOR):
    """Fit a model of the standardised truth on everything measured so far.

    Returns ``(predict_fn, source)`` where ``predict_fn(indices) -> (m, s)`` in
    z-units. Falls back to a flat prior when there is too little to fit on,
    because a prior from three points is worse than no prior at all.
    """
    from .surrogate import make_surrogate

    pooled = unbiased_z_estimates(oracle)
    idx = sorted(pooled)
    if len(idx) < 8:
        return (lambda indices: (np.zeros(len(indices)), np.ones(len(indices))),
                "flat (too few observations to fit)")

    X = objective.pool.features[idx]
    y = np.array([pooled[i][0] for i in idx], dtype=float)
    w = np.array([pooled[i][1] for i in idx], dtype=float)
    if len(np.unique(np.round(y, 12))) < 2:
        return (lambda indices: (np.zeros(len(indices)), np.ones(len(indices))),
                "flat (measurements carry no variation)")

    model = make_surrogate(surrogate_kind, seed=seed).fit(X, y, weights=w)

    def predict(indices):
        m, s = model.predict(objective.pool.features[list(indices)])
        # Floored so the prior informs the evidence rather than overruling it;
        # see PRIOR_SD_FLOOR for why the number is what it is.
        return (np.asarray(m, dtype=float),
                np.clip(np.asarray(s, dtype=float), prior_sd_floor, None))

    return predict, surrogate_kind


def compute_posteriors(oracle, objective, *, use_prior: bool = True,
                       surrogate_kind: str = "random_forest",
                       seed: int = 0,
                       prior_sd_floor: float = PRIOR_SD_FLOOR,
                       ) -> tuple[dict[int, CompoundPosterior], str]:
    """Posterior over the true value for every compound the campaign measured."""
    mu, sigma = oracle_scale(oracle)
    pooled = unbiased_z_estimates(oracle)
    confirmed = oracle.confirmed_indices()
    best = oracle.best_estimate_per_index()
    counts: dict[int, int] = {}
    for o in oracle.observations:
        counts[o.index] = counts.get(o.index, 0) + 1

    idx = sorted(pooled)
    if use_prior:
        predict, source = fit_prior(oracle, objective, surrogate_kind, seed,
                                    prior_sd_floor)
        prior_m, prior_s = predict(idx)
    else:
        prior_m, prior_s = np.zeros(len(idx)), np.ones(len(idx))
        source = "flat N(0,1)"

    out: dict[int, CompoundPosterior] = {}
    for position, i in enumerate(idx):
        z_hat, tau_like = pooled[i]
        m, s = float(prior_m[position]), float(prior_s[position])
        tau_prior = 1.0 / max(s * s, 1e-12)

        tau_post = tau_prior + tau_like
        z_post = (m * tau_prior + z_hat * tau_like) / max(tau_post, 1e-12)
        sd_post = float(np.sqrt(1.0 / max(tau_post, 1e-12)))

        raw_value, raw_fid = best.get(i, (float("nan"), 0.0))
        out[i] = CompoundPosterior(
            index=int(i),
            posterior_mean=z_post * sigma + mu,
            posterior_std=sd_post * sigma,
            raw_value=float(raw_value),
            raw_fidelity=float(raw_fid),
            prior_mean=m * sigma + mu,
            n_observations=counts.get(i, 0),
            confirmed=i in confirmed,
        )
    return out, source


def build_shortlist(oracle, objective, k: int, *, policy: str = "posterior",
                    lam: float = 1.0, surrogate_kind: str = "random_forest",
                    seed: int = 0,
                    prior_sd_floor: float = PRIOR_SD_FLOOR) -> ShortlistResult:
    """The k compounds this campaign would hand over, under a named policy.

    ``raw`` reproduces the original rule exactly, so the two can be scored
    against each other on identical evidence with no campaign re-run.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown shortlist policy {policy!r}; choose from {list(POLICIES)}")

    confirming = {name for name, ev in oracle.ladder.items() if ev.confirms}

    if policy == "raw":
        best: dict[int, tuple[float, float]] = {}
        for o in oracle.observations:
            if o.evaluator not in confirming:
                continue
            if o.index not in best or o.fidelity > best[o.index][1]:
                best[o.index] = (o.value, o.fidelity)
        picked = sorted(best, key=lambda i: -best[i][0])[:k]
        return ShortlistResult("raw", [int(i) for i in picked], {}, "none")

    posteriors, source = compute_posteriors(
        oracle, objective,
        use_prior=(policy != "posterior_flat"),
        surrogate_kind=surrogate_kind, seed=seed, prior_sd_floor=prior_sd_floor,
    )
    # Eligibility is unchanged: a compound no confirming evaluator ever touched
    # is not a result, however good the model thinks it is.
    eligible = [i for i, p in posteriors.items() if p.confirmed]

    if policy == "posterior_lcb":
        def key(i: int) -> float:
            p = posteriors[i]
            return -(p.posterior_mean - lam * p.posterior_std)
    else:
        def key(i: int) -> float:
            return -posteriors[i].posterior_mean

    picked = sorted(eligible, key=key)[:k]
    return ShortlistResult(policy, [int(i) for i in picked], posteriors, source)


def score_all_policies(oracle, objective, k: int, *, lam: float = 1.0,
                       surrogate_kind: str = "random_forest",
                       seed: int = 0,
                       prior_sd_floor: float = PRIOR_SD_FLOOR) -> dict[str, dict]:
    """Recall of the true top-k under every policy, on one campaign's evidence.

    This is what makes the comparison honest and cheap at once: every policy
    sees exactly the same measurements, so any difference between them is the
    decision rule and nothing else. No campaign is run twice.
    """
    from .metrics import recall_at, recall_at_tie_aware, true_top_k

    truth = np.asarray(objective.true_values, dtype=float)
    target = true_top_k(truth, k)
    out: dict[str, dict] = {}
    for policy in POLICIES:
        res = build_shortlist(oracle, objective, k, policy=policy, lam=lam,
                              surrogate_kind=surrogate_kind, seed=seed,
                              prior_sd_floor=prior_sd_floor)
        out[policy] = {
            "recall_at_k": recall_at(res.indices, target),
            # Reported alongside, always. On a synthetic landscape the two are
            # identical; on real docking output they are not, and a reader
            # should be able to see which they are looking at.
            "recall_tie_aware": recall_at_tie_aware(res.indices, truth, k),
            "shortlist_size": len(res.indices),
            "prior_source": res.prior_source,
        }
    return out


def calibration(oracle, objective, *, surrogate_kind: str = "random_forest",
                seed: int = 0, levels=(0.5, 0.8, 0.95)) -> dict:
    """Is the posterior honest about its own uncertainty?

    For each credible level, the share of compounds whose true value actually
    falls inside the interval. A posterior claiming 95% coverage and delivering
    60% is overconfident, and ranking by it would be a different kind of mistake
    from the one this module set out to fix -- so it is measured rather than
    assumed.
    """
    from scipy.stats import norm

    posteriors, _ = compute_posteriors(oracle, objective, use_prior=True,
                                       surrogate_kind=surrogate_kind, seed=seed)
    truth = np.asarray(objective.true_values, dtype=float)
    out = {"n": len(posteriors)}
    for level in levels:
        z = float(norm.ppf(0.5 + level / 2.0))
        inside = sum(
            1 for i, p in posteriors.items()
            if abs(truth[i] - p.posterior_mean) <= z * max(p.posterior_std, 1e-12)
        )
        out[f"coverage_{int(level * 100)}"] = inside / max(len(posteriors), 1)
    return out

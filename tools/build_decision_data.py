#!/usr/bin/env python3
"""Export the two new decision layers as data the site can render.

Three things go into `site/data/decisions.json`, each chosen because it is a
*decision* that is hard to argue about in prose and obvious in a picture:

1. **Raw against posterior shortlist.** The same campaign, the same evidence,
   two ranking rules. Every compound that one rule hands over and the other
   does not, with how far the posterior moved it and whether it was really a
   top-k compound. This is where a lucky reading being corrected becomes
   something you can point at.
2. **The budget curve.** Recall against budget under each policy, read from the
   `shortlist_policy` experiment. The raw curve goes down in places; that is the
   defect, drawn.
3. **Where the portfolio put its budget.** Round by round, which target each
   allocator chose and what it had found so far.

Run:
    python tools/build_decision_data.py
    python tools/build_decision_data.py --target cdk2#0 --budget 480
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.metrics import json_safe, true_top_k  # noqa: E402
from src.objectives.screening import VirtualScreeningObjective  # noqa: E402
from src.portfolio import make_priors, run_portfolio_campaign  # noqa: E402
from src.screening_campaign import run_screening_campaign  # noqa: E402
from src.shortlist import build_shortlist, compute_posteriors  # noqa: E402


def shortlist_comparison(target: str, budget: float, k: int, decoys: int,
                         seed: int) -> dict:
    """One campaign, two ranking rules, every disagreement between them."""
    objective = VirtualScreeningObjective(target, n_decoys=decoys)
    result = run_screening_campaign(
        objective=objective, planner="always_docking", budget=budget,
        n_rounds=18, top_k=k, seed=seed, verbose=False,
        score_every_shortlist_policy=True)
    oracle = result.oracle

    truth = np.asarray(objective.true_values, dtype=float)
    target_set = set(int(i) for i in true_top_k(truth, k))
    posteriors, prior_source = compute_posteriors(oracle, objective, seed=seed)

    lists = {policy: build_shortlist(oracle, objective, k, policy=policy, seed=seed).indices
             for policy in ("raw", "posterior", "posterior_lcb")}
    rank = {policy: {idx: pos for pos, idx in enumerate(ids)}
            for policy, ids in lists.items()}

    rows = []
    for idx in sorted(set().union(*[set(v) for v in lists.values()])):
        p = posteriors.get(idx)
        rows.append({
            "index": int(idx),
            "smiles": objective.smiles_at(int(idx)),
            "raw": round(float(p.raw_value), 4) if p else None,
            "posterior": round(float(p.posterior_mean), 4) if p else None,
            "posterior_sd": round(float(p.posterior_std), 4) if p else None,
            "shrinkage": round(float(p.shrinkage), 4) if p else None,
            "true_value": round(float(truth[idx]), 4),
            "is_true_top_k": idx in target_set,
            "rank_raw": rank["raw"].get(idx),
            "rank_posterior": rank["posterior"].get(idx),
            "rank_lcb": rank["posterior_lcb"].get(idx),
        })

    return {
        "target": target, "budget": budget, "k": k, "seed": seed,
        "library_size": len(objective.pool),
        "prior_source": prior_source,
        "n_confirmed": result.metrics["n_confirmed"],
        "recall": {policy: stats["recall_at_k"]
                   for policy, stats in result.metrics["by_shortlist_policy"].items()},
        "compounds": rows,
        # The headline the picture is for: compounds the raw rule would have
        # handed over that the posterior drops, and what they turned out to be.
        "dropped_by_posterior": [r for r in rows
                                 if r["rank_raw"] is not None and r["rank_posterior"] is None],
        "rescued_by_posterior": [r for r in rows
                                 if r["rank_raw"] is None and r["rank_posterior"] is not None],
    }


def budget_curves(path: Path) -> list[dict]:
    """Recall against budget under each policy, from the experiment's output."""
    summary_file = path / "summary.json"
    if not summary_file.exists():
        return []
    summary = json.loads(summary_file.read_text())
    out = []
    for entry in summary:
        out.append({
            "target": entry["target"], "k": entry["k"],
            "curves": {policy: [{"budget": float(b), "recall": v}
                                for b, v in sorted(curve.items(), key=lambda kv: float(kv[0]))]
                       for policy, curve in entry["curves"].items()},
            "inversion": entry["inversion"],
        })
    return out


def portfolio_traces(names: list[str], budget: float, decoys: int, k: int,
                     correlation: float, seed: int) -> dict:
    """Where each allocator put the budget, round by round."""
    objs = {n: VirtualScreeningObjective(n, n_decoys=decoys) for n in names}
    yields = {n: float(np.sort(np.asarray(o.true_values))[-k:].mean())
              for n, o in objs.items()}
    priors = make_priors(names, yields, correlation=correlation, seed=seed)

    traces = {}
    for allocator in ("uniform", "greedy_prior", "bandit_target", "hit_seeking"):
        res = run_portfolio_campaign(
            objectives=dict(objs), priors=priors, allocator=allocator,
            budget=budget, batch_size=16, top_k=k, seed=seed)
        traces[allocator] = {
            "metrics": res.metrics,
            "per_target": res.per_target,
            "log": res.allocation_log,
        }
    return {
        "targets": names, "budget": budget, "k": k,
        "prior_correlation": correlation,
        "priors": {n: p.as_dict() for n, p in priors.items()},
        "allocators": traces,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="egfr#1",
                    help="the landscape the shortlist comparison is drawn from")
    ap.add_argument("--budget", type=float, default=960.0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--decoys", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--portfolio-targets", nargs="+",
                    default=["egfr#0", "cdk2#0", "cmet#0", "egfr#1", "cdk2#1"])
    ap.add_argument("--portfolio-budget", type=float, default=480.0)
    ap.add_argument("--portfolio-decoys", type=int, default=600)
    ap.add_argument("--from-experiment", default="examples/shortlist_policy")
    ap.add_argument("--out", default="site/data/decisions.json")
    args = ap.parse_args()

    print(f"shortlist comparison on {args.target} at budget {args.budget:g}, k={args.k} ...")
    comparison = shortlist_comparison(args.target, args.budget, args.k,
                                      args.decoys, args.seed)
    print("  recall: " + ", ".join(f"{p} {v:.3f}" for p, v in comparison["recall"].items()))
    print(f"  posterior dropped {len(comparison['dropped_by_posterior'])} compounds "
          f"the raw rule would have handed over")

    print("budget curves from the shortlist_policy experiment ...")
    curves = budget_curves(Path(args.from_experiment))
    print(f"  {len(curves)} curves")

    print(f"portfolio traces over {len(args.portfolio_targets)} targets ...")
    portfolio = portfolio_traces(args.portfolio_targets, args.portfolio_budget,
                                 args.portfolio_decoys, 25, 0.5, args.seed)
    for name, trace in portfolio["allocators"].items():
        m = trace["metrics"]
        print(f"  {name:14s} {m['targets_with_a_hit']}/{m['n_targets']} targets with a hit, "
              f"{m['total_confirmed_hits']} hits total")

    payload = {
        "generated_by": "tools/build_decision_data.py",
        "shortlist_comparison": comparison,
        "budget_curves": curves,
        "portfolio": portfolio,
        "note": ("Every affinity value behind these panels comes from a documented "
                 "structural-and-property model, not a docking engine. The decisions "
                 "are real; the chemistry they are made about is simulated."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_safe(payload), indent=1))
    print(f"\nwritten to {out}  ({out.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()

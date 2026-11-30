#!/usr/bin/env python3
"""Everything that can be asked of a measured landscape, asked of one.

Every result in this repository until now ran on `affinity_model` -- a
documented function of descriptors and chemotype similarity. It was honest
about being a model, and every number carried the asterisk: *this is not a
prediction about any compound*.

This runs the same questions against **real AutoDock Vina scores**: subsets of
the Enamine library docked against AmpC beta-lactamase, published with MolPAL
(Graff, Shakhnovich & Coley, Chemical Science 2021) -- the paper this project
already cites as the proof that pool-based active learning works at scale.

Three questions, in the order they matter:

1. **Does active learning beat random on a real landscape?** The floor. If a
   surrogate cannot beat random selection on measured scores, nothing else in
   this repository is worth reading.
2. **Does the posterior shortlist result survive?** It was found on synthetic
   data. A result that only holds on the landscape that produced it is a
   property of that landscape.
3. **Does the inverted budget curve appear on real data?** The unexplained
   finding. If it is an artefact of the smooth synthetic landscape it should
   vanish here; if it is a property of noisy measurement under selection it
   should not.

What this does *not* run, and why: `method_selection`. This dataset has one
column of docking scores, so the cheap rungs are still simulated by degrading
them. Comparing methods on a simulated disagreement, dressed in a real
dataset's name, would look more real without being more real.

Run:
    python experiments/real_scores.py --seeds 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.metrics import tie_ambiguity  # noqa: E402
from src.real_data import DATASETS, describe, load_objective, sha256  # noqa: E402
from src.screening_campaign import run_screening_campaign  # noqa: E402
from src.shortlist import POLICIES, score_all_policies  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ampc_10k", choices=sorted(DATASETS))
    ap.add_argument("--compounds", type=int, default=4000)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--budgets", nargs="+", type=float, default=[300.0, 600.0, 1200.0])
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 50])
    ap.add_argument("--planners", nargs="+",
                    default=["random", "always_docking", "cascade"])
    ap.add_argument("--out", default="examples/real_scores")
    args = ap.parse_args()

    ds = DATASETS[args.dataset]
    print(describe(args.dataset))
    objective = load_objective(args.dataset, n_compounds=args.compounds)
    truth = np.asarray(objective.true_values, dtype=float)
    digest = sha256(ds.path)
    print(f"pool {len(objective.pool)} compounds, sha256 {digest[:16]}")

    ambiguity = {k: tie_ambiguity(truth, k) for k in args.ks}
    for k, a in ambiguity.items():
        print(f"  k={k:3d}: cutoff {a['cutoff']:.2f}, {a['compounds_at_cutoff']} compounds "
              f"tied there, {a['excluded_by_tie_break']} excluded by tie-break")

    records: list[dict] = []
    for budget in args.budgets:
        print(f"\n=== budget {budget:g}")
        for planner in args.planners:
            for seed in range(args.seeds):
                res = run_screening_campaign(
                    objective=objective, planner=planner, budget=budget,
                    n_rounds=18, top_k=max(args.ks), seed=seed, verbose=False)
                for k in args.ks:
                    table = score_all_policies(res.oracle, objective, k, seed=seed)
                    for policy, stats in table.items():
                        records.append({
                            "budget": budget, "planner": planner, "seed": seed,
                            "k": k, "policy": policy,
                            "recall": stats["recall_at_k"],
                            "recall_tie_aware": stats["recall_tie_aware"],
                            "n_confirmed": res.metrics["n_confirmed"],
                        })
            for k in args.ks:
                rows = [r for r in records if r["budget"] == budget
                        and r["planner"] == planner and r["k"] == k
                        and r["policy"] == "raw"]
                strict = float(np.mean([r["recall"] for r in rows]))
                tie = float(np.mean([r["recall_tie_aware"] for r in rows]))
                print(f"  {planner:16s} k={k:3d}  recall {strict:.3f}  "
                      f"tie-aware {tie:.3f}  (+{tie - strict:.3f})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.json").write_text(json.dumps(records, indent=2))

    def mean(metric="recall_tie_aware", **f):
        v = [r[metric] for r in records if all(r[kk] == vv for kk, vv in f.items())]
        return float(np.mean(v)) if v else float("nan")

    # ---- 1. does active learning beat random? ----------------------------
    rnd = mean(policy="raw", planner="random")
    act = mean(policy="raw", planner="always_docking")

    # ---- 2. does the posterior result survive? ---------------------------
    pol_means = {p: mean(policy=p) for p in POLICIES}
    paired = {}
    for p in POLICIES:
        if p == "raw":
            continue
        diffs = []
        for r in records:
            if r["policy"] != p:
                continue
            base = next((x for x in records
                         if x["policy"] == "raw" and x["seed"] == r["seed"]
                         and x["budget"] == r["budget"] and x["k"] == r["k"]
                         and x["planner"] == r["planner"]), None)
            if base:
                diffs.append(r["recall_tie_aware"] - base["recall_tie_aware"])
        try:
            from scipy.stats import wilcoxon
            pv = float(wilcoxon(diffs).pvalue) if any(d != 0 for d in diffs) else 1.0
        except Exception:  # noqa: BLE001
            pv = float("nan")
        paired[p] = (float(np.mean(diffs)), pv, sum(1 for d in diffs if d > 0),
                     sum(1 for d in diffs if d < 0), len(diffs))

    # ---- 3. is the budget curve monotone? --------------------------------
    curves = {}
    for p in POLICIES:
        for k in args.ks:
            curve = {b: mean(policy=p, k=k, planner="always_docking", budget=b)
                     for b in args.budgets}
            worst = 0.0
            bs = sorted(curve)
            for i, lo in enumerate(bs):
                for hi in bs[i + 1:]:
                    worst = max(worst, curve[lo] - curve[hi])
            curves[(p, k)] = (curve, worst)

    lines = [
        "# The same questions, on measured docking scores",
        "",
        f"**Dataset.** {describe(args.dataset)}",
        "",
        f"`{ds.filename}`, sha256 `{digest}`, subsampled to {len(objective.pool)} "
        f"compounds stratified by score. {len(args.planners)} planners x "
        f"{len(args.budgets)} budgets x {len(args.ks)} shortlist sizes x {args.seeds} "
        f"paired seeds.",
        "",
        "Every true value below is a docking score a real program produced. The "
        "*ladder* is still simulated -- this dataset has one column of scores, so the "
        "cheap rungs are generated by degrading them with the noise model in "
        "`evaluators.py`. That is why `method_selection` is not re-run here.",
        "",
        "## Ties, and why the metric had to change first",
        "",
        "| k | cutoff | compounds at cutoff | counted inside | excluded by tie-break |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k, a in ambiguity.items():
        lines.append(f"| {k} | {a['cutoff']:.2f} | {a['compounds_at_cutoff']} | "
                     f"{a['counted_inside']} | **{a['excluded_by_tie_break']}** |")
    lines += [
        "",
        "AutoDock Vina reports to 0.1 kcal/mol, so a real library has heavy ties. The "
        "synthetic landscapes have essentially none. Under the original `recall_at_k`, "
        "compounds scoring *exactly* the cutoff are counted as misses whenever "
        "`argsort` put a different equally good compound inside the top k -- so the "
        "metric would be partly measuring a coin flip the campaign never saw.",
        "",
        "`recall_at_tie_aware` scores a shortlist entry on whether it clears the k-th "
        "best true value. With no ties it is *identical* to the old metric, so nothing "
        "already reported moves; there is a test asserting that. Both are reported "
        "below so the gap is visible rather than quietly corrected.",
        "",
        "## 1. Does active learning beat random on a real landscape?",
        "",
        "| planner | tie-aware recall |", "|---|---:|",
    ]
    for planner in args.planners:
        lines.append(f"| `{planner}` | {mean(policy='raw', planner=planner):.3f} |")
    lines += ["", (f"`always_docking` {act:.3f} against random {rnd:.3f}: "
                   f"a factor of {act / max(rnd, 1e-9):.1f}." if act > rnd else
                   f"**Random beat the surrogate** ({rnd:.3f} against {act:.3f}). On a "
                   f"real landscape the active-learning loop is not earning its place, "
                   f"and that invalidates more of this repository than any other result "
                   f"in it.")]

    lines += ["", "## 2. Does the posterior shortlist result survive?", "",
              "| policy | tie-aware recall | vs `raw` | wins/losses | p |",
              "|---|---:|---:|---:|---:|",
              f"| `raw` | {pol_means['raw']:.3f} | -- | -- | -- |"]
    for p in POLICIES:
        if p == "raw":
            continue
        d, pv, w, ll, n = paired[p]
        lines.append(f"| `{p}` | {pol_means[p]:.3f} | {d:+.3f} | {w}/{ll} of {n} | "
                     f"{pv:.3g} |")

    best = max(POLICIES, key=lambda p: pol_means[p])
    lines += ["", f"On synthetic data `posterior_lcb` won at 0.520 against `raw`'s 0.455. "
                  f"Here the best policy is `{best}` at {pol_means[best]:.3f} against "
                  f"`raw`'s {pol_means['raw']:.3f}."]
    d_lcb = paired.get("posterior_lcb", (0, 1, 0, 0, 0))
    if d_lcb[0] > 0 and d_lcb[1] < 0.05:
        lines.append(
            f"\n**The result survives contact with real data.** `posterior_lcb` is "
            f"{d_lcb[0]:+.3f} over `raw` with p = {d_lcb[1]:.3g} -- found on a modelled "
            f"landscape, confirmed on a measured one. That is the one claim in this "
            f"repository that has now been tested twice on different data and held "
            f"both times.")
    elif d_lcb[0] > 0:
        lines.append(
            f"\n`posterior_lcb` is {d_lcb[0]:+.3f} over `raw` but with p = {d_lcb[1]:.3g}, "
            f"so the direction repeats and the significance does not. Treat the synthetic "
            f"result as suggestive rather than established until it is run at more seeds.")
    else:
        lines.append(
            f"\n**The result did not survive.** `posterior_lcb` is {d_lcb[0]:+.3f} against "
            f"`raw` here, having been +0.065 on synthetic data. A finding that reverses "
            f"when the landscape becomes real was a property of the landscape. The "
            f"synthetic claim should be withdrawn, not averaged with this one.")

    lines += ["", "## 3. Does the inverted budget curve appear on real data?", "",
              "| policy | k | " + " | ".join(f"budget {b:.0f}" for b in args.budgets) +
              " | worst inversion |",
              "|---|---:|" + "---:|" * (len(args.budgets) + 1)]
    for (p, k), (curve, worst) in sorted(curves.items()):
        cells = " | ".join(f"{curve[b]:.3f}" for b in args.budgets)
        lines.append(f"| `{p}` | {k} | {cells} | {worst:.3f} |")

    raw_inv = max(curves[("raw", k)][1] for k in args.ks)
    if raw_inv > 0.02:
        lines += ["", f"**It appears on real data too.** The worst drop in recall caused "
                      f"by *raising* the budget is {raw_inv:.3f}. So it is not an artefact "
                      f"of the smooth synthetic landscape -- it is a property of ranking by "
                      f"noisy measurements under selection, and it survives on measured "
                      f"docking scores. Still unexplained, now harder to dismiss."]
    else:
        lines += ["", f"**It does not appear here** (worst drop {raw_inv:.3f}). On a real "
                      f"landscape, spending more did not make the shortlist worse. That "
                      f"points at the synthetic landscape as the source -- most likely its "
                      f"smoothness, which lets a lucky reading travel further up a ranking "
                      f"than a quantised real score can. The synthetic finding should be "
                      f"reported as an artefact unless it reappears on another real set."]

    lines += ["", "---", "",
              "**What is still simulated.** The ladder. One column of docking scores "
              "cannot disagree with itself, so the cheap rungs are degraded copies of the "
              "real one. Questions about *which compound to measure* and *how to rank "
              "what was measured* are answered here against a real objective; questions "
              "about *which method to use* are not, and are not asked.",
              "",
              f"Reproduce: `python experiments/real_scores.py --dataset {args.dataset} "
              f"--seeds {args.seeds}`. The data is fetched from the MolPAL repository on "
              f"first run and cached under `data/real/`."]

    (out / "report.md").write_text("\n".join(lines))
    (out / "provenance.json").write_text(json.dumps(
        {"dataset": ds.as_dict(), "sha256": digest,
         "pool_size": len(objective.pool), "tie_ambiguity": ambiguity}, indent=2))
    print(f"\nactive {act:.3f} vs random {rnd:.3f}; best policy {best} "
          f"{pol_means[best]:.3f} -> {out}/report.md")


if __name__ == "__main__":
    main()

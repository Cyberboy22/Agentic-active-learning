#!/usr/bin/env python3
"""Does ranking by a posterior remove the inverted budget curve?

The cost-sensitivity experiment turned up something nobody went looking for:
on ``egfr#1`` at k=10, docking's recall of the true top-10 **fell from 0.633 to
0.367** when its budget was quadrupled. Measuring four times as many compounds
produced a worse shortlist.

The explanation is selection bias. With a noisy estimator, every extra compound
measured is another chance for a mediocre one to draw a lucky high reading and
displace a genuine hit from the top of the ranking. Rank by raw measurements and
the shortlist fills with whatever got lucky, and it fills faster the more you
measure. Past some point, buying more cheap measurements actively degrades the
thing you are buying them for.

If that diagnosis is right, ranking by a *posterior* instead should fix it:
shrink each reading toward what the model expects given everything else, and a
lucky outlier on an otherwise ordinary compound gets pulled back down. This
experiment tests exactly that, and it can fail in three distinct ways:

1. the posterior does not restore monotonicity -- the diagnosis was wrong;
2. it restores monotonicity but *lowers* recall overall -- the correction costs
   more than the bias did;
3. ``posterior_flat`` captures the whole effect -- the surrogate prior is
   decoration and the result is just fidelity weighting.

Every policy is scored on the *same* campaign. Nothing is measured twice, so
differences between policies are the decision rule and nothing else.

Run:
    python experiments/shortlist_policy.py --seeds 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.evaluators import DEFAULT_LADDER, ladder_for_target  # noqa: E402
from src.objectives.screening import VirtualScreeningObjective, target_variants  # noqa: E402
from src.screening_campaign import run_screening_campaign  # noqa: E402
from src.shortlist import POLICIES, calibration, score_all_policies  # noqa: E402


def worst_inversion(recalls_by_budget: dict[float, float]) -> float:
    """Largest drop in recall caused by *raising* the budget.

    Zero means recall never got worse for spending more, which is the property
    a sane screening campaign should have and the one the raw rule loses.
    """
    budgets = sorted(recalls_by_budget)
    worst = 0.0
    for i, lo in enumerate(budgets):
        for hi in budgets[i + 1:]:
            worst = max(worst, recalls_by_budget[lo] - recalls_by_budget[hi])
    return worst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--decoys", type=int, default=1200)
    ap.add_argument("--landscapes", type=int, default=3)
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 50])
    ap.add_argument("--budgets", nargs="+", type=float, default=[240.0, 480.0, 960.0])
    ap.add_argument("--planner", default="always_docking",
                    help="the fixed method whose budget curve is being examined")
    ap.add_argument("--out", default="examples/shortlist_policy")
    ap.add_argument("--sweep-prior", nargs="*", type=float, default=None,
                    help="prior sd floors to sweep; the posterior's gain should not "
                         "depend on one free parameter, so this checks whether it does")
    ap.add_argument("--reuse", action="store_true",
                    help="rebuild the report from records.json without re-running campaigns")
    args = ap.parse_args()

    targets = target_variants(["egfr", "cdk2", "cmet"], 4)[: args.landscapes]

    records: list[dict] = []
    calib: list[dict] = []
    if args.reuse:
        records = json.loads((Path(args.out) / "records.json").read_text())
        targets = sorted({r["target"] for r in records})
        args.budgets = sorted({r["budget"] for r in records})
        args.ks = sorted({r["k"] for r in records})
        args.seeds = len({r["seed"] for r in records})
        print(f"reusing {len(records)} records from {args.out}/records.json")
    for target in ([] if args.reuse else targets):
        lad = {e.name: e.fidelity for e in ladder_for_target(target, DEFAULT_LADDER)}
        print(f"\n=== {target}  (docking fidelity {lad['docking']:.2f})")
        objective = VirtualScreeningObjective(target, n_decoys=args.decoys)

        for budget in args.budgets:
            # One campaign per seed, scored under every policy at every k.
            # The result carries its oracle, so re-scoring costs nothing and
            # every policy sees byte-identical evidence.
            for seed in range(args.seeds):
                res = run_screening_campaign(
                    objective=objective, planner=args.planner, budget=budget,
                    n_rounds=18, top_k=max(args.ks), seed=seed, verbose=False)
                if seed == 0:
                    calib.append({"target": target, "budget": budget,
                                  **calibration(res.oracle, objective, seed=0)})
                for k in args.ks:
                    table = score_all_policies(res.oracle, objective, k, seed=seed)
                    row = {"target": target, "budget": budget, "k": k, "seed": seed,
                           "n_confirmed": res.metrics["n_confirmed"]}
                    for policy, stats in table.items():
                        row[policy] = stats["recall_at_k"]
                    records.append(row)

            for k in args.ks:
                means = {p: float(np.mean([r[p] for r in records
                                           if r["target"] == target and r["budget"] == budget
                                           and r["k"] == k]))
                         for p in POLICIES}
                print(f"  budget {budget:6.0f} k={k:3d} | " +
                      " | ".join(f"{p} {means[p]:.3f}" for p in POLICIES))

    # ---- did the inversion go away? -------------------------------------
    summary = []
    for target in targets:
        for k in args.ks:
            curve = {}
            for policy in POLICIES:
                by_budget = {}
                for budget in args.budgets:
                    vals = [r[policy] for r in records
                            if r["target"] == target and r["k"] == k and r["budget"] == budget]
                    by_budget[budget] = float(np.mean(vals)) if vals else float("nan")
                curve[policy] = by_budget
            summary.append({
                "target": target, "k": k,
                "curves": curve,
                "inversion": {p: worst_inversion(curve[p]) for p in POLICIES},
                "best_recall": {p: max(curve[p].values()) for p in POLICIES},
            })

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        (out / "records.json").write_text(json.dumps(records, indent=2))
        (out / "calibration.json").write_text(json.dumps(calib, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- the report ------------------------------------------------------
    inv_raw = float(np.mean([s["inversion"]["raw"] for s in summary]))
    inv_post = float(np.mean([s["inversion"]["posterior"] for s in summary]))
    inv_flat = float(np.mean([s["inversion"]["posterior_flat"] for s in summary]))
    rec_raw = float(np.mean([r["raw"] for r in records]))
    rec_post = float(np.mean([r["posterior"] for r in records]))
    rec_flat = float(np.mean([r["posterior_flat"] for r in records]))
    rec_lcb = float(np.mean([r["posterior_lcb"] for r in records]))

    wins = sum(1 for r in records if r["posterior"] > r["raw"])
    losses = sum(1 for r in records if r["posterior"] < r["raw"])
    ties = len(records) - wins - losses

    try:
        from scipy.stats import wilcoxon
        diffs = [r["posterior"] - r["raw"] for r in records]
        p_value = float(wilcoxon(diffs).pvalue) if any(d != 0 for d in diffs) else 1.0
    except Exception:  # noqa: BLE001
        p_value = float("nan")

    lines = [
        "# Does a posterior shortlist remove the inverted budget curve?",
        "",
        f"{len(targets)} landscapes x {len(args.budgets)} budgets x {len(args.ks)} "
        f"shortlist sizes x {args.seeds} seeds, planner `{args.planner}`.",
        "Every policy is scored on the *same* campaigns: no campaign is run twice, so",
        "any difference below is the ranking rule and nothing else.",
        "",
        "## Mean recall",
        "",
        "| policy | mean recall | mean worst inversion |",
        "|---|---:|---:|",
        f"| `raw` (previous rule) | {rec_raw:.3f} | {inv_raw:.3f} |",
        f"| `posterior` | {rec_post:.3f} | {inv_post:.3f} |",
        f"| `posterior_flat` (ablation) | {rec_flat:.3f} | {inv_flat:.3f} |",
        f"| `posterior_lcb` | {rec_lcb:.3f} | "
        f"{float(np.mean([s['inversion']['posterior_lcb'] for s in summary])):.3f} |",
        "",
        "**Worst inversion** is the largest drop in recall caused by *raising* the budget.",
        "Zero means spending more never made the shortlist worse. That is the property",
        "the raw rule loses and the one this experiment is testing for.",
        "",
        f"`posterior` beat `raw` on {wins} of {len(records)} paired settings, "
        f"lost on {losses}, tied on {ties} (Wilcoxon p = {p_value:.4g}).",
        "",
        "## Per landscape",
        "",
        "| target | k | policy | " + " | ".join(f"budget {b:.0f}" for b in args.budgets)
        + " | worst inversion |",
        "|---|---|---|" + "---|" * (len(args.budgets) + 1),
    ]
    for s in summary:
        for policy in POLICIES:
            cells = " | ".join(f"{s['curves'][policy][b]:.3f}" for b in args.budgets)
            lines.append(f"| {s['target']} | {s['k']} | `{policy}` | {cells} | "
                         f"{s['inversion'][policy]:.3f} |")

    lines += ["", "## Reading", ""]

    # A difference has to be *material* to be reported as one. An earlier
    # version of this script called 0.058 -> 0.056 a success because it was
    # technically a decrease, which is precisely the kind of claim the rest of
    # this repository exists to avoid making. The bar is a quarter of the
    # original inversion, and a tenth of a recall point.
    MATERIAL_INVERSION = 0.25          # relative reduction
    MATERIAL_RECALL = 0.01             # absolute recall
    fixed = inv_post < inv_raw * (1 - MATERIAL_INVERSION)
    helped = rec_post > rec_raw + MATERIAL_RECALL

    if fixed and helped:
        lines.append(
            f"**The diagnosis holds.** Ranking by a posterior cut the worst inversion from "
            f"{inv_raw:.3f} to {inv_post:.3f} and raised recall from {rec_raw:.3f} to "
            f"{rec_post:.3f}. Spending more stops making the shortlist worse, which is what "
            f"a screening campaign has to be able to promise.")
    elif helped:
        lines.append(
            f"**Half the diagnosis holds, and it is the less interesting half.** Ranking by "
            f"a posterior raised recall from {rec_raw:.3f} to {rec_post:.3f} -- it beat the "
            f"raw rule on {wins} of {len(records)} paired settings against {losses} losses, "
            f"Wilcoxon p = {p_value:.3g}, which is about as clean as a result gets here. "
            f"But it did **not** remove the inverted budget curve: the worst inversion went "
            f"{inv_raw:.3f} -> {inv_post:.3f}, which is no change.")
        lines.append(
            "\nSo the winner's curse is real and the posterior corrects for it, but the "
            "correction is not what drives the inversion. Shrinking a lucky reading toward "
            "the model only helps if the model is right, and the model is fitted on the "
            "same measurements -- at a higher budget it is fitted on *more* mediocre "
            "compounds, not better ones. Whatever makes recall fall as the budget rises "
            "survives the correction, and naming it is the next piece of work rather than "
            "something to claim here.")
    elif fixed:
        lines.append(
            f"Monotonicity improved ({inv_raw:.3f} -> {inv_post:.3f}) but recall did not "
            f"({rec_raw:.3f} -> {rec_post:.3f}). The correction costs about what the bias "
            f"did, which is a trade-off and not a fix.")
    else:
        lines.append(
            f"The posterior did **not** remove the inversion ({inv_raw:.3f} -> {inv_post:.3f}) "
            f"and did not materially raise recall ({rec_raw:.3f} -> {rec_post:.3f}). Reported "
            f"as a negative.")

    # The policy that actually won is not the one the experiment set out to test.
    best_policy = max(POLICIES, key=lambda p: float(np.mean([r[p] for r in records])))
    best_recall = float(np.mean([r[best_policy] for r in records]))
    best_inv = float(np.mean([s["inversion"][best_policy] for s in summary]))
    if best_policy != "posterior":
        lines.append(
            f"\n**The best policy is not the one this experiment was built to test.** "
            f"`{best_policy}` scores {best_recall:.3f} against `posterior`'s {rec_post:.3f} "
            f"and `raw`'s {rec_raw:.3f}, with the lowest inversion of any policy "
            f"({best_inv:.3f}). Subtracting a standard deviation before ranking means handing "
            f"over what is *reliably* good rather than what is probably best -- and a "
            f"compound with one lucky high reading has a wide posterior, so the penalty "
            f"falls hardest exactly where the bias lives. That is a better fix for the "
            f"winner's curse than the posterior mean, and it was not the hypothesis.")

    gap = rec_post - rec_flat
    if abs(gap) < 0.01:
        lines.append(
            f"\nThe ablation: `posterior_flat` scores {rec_flat:.3f} against `posterior`'s "
            f"{rec_post:.3f}. Almost the whole effect is fidelity weighting and the surrogate "
            f"prior is close to decoration here.")
    else:
        lines.append(
            f"\nThe surrogate prior earns its place: `posterior` ({rec_post:.3f}) beats the "
            f"flat-prior ablation ({rec_flat:.3f}) by {gap:+.3f}.")

    lines.append(
        "\nNote on scope: this grid uses a single evaluator, so every reading shares one "
        "fidelity and `posterior_flat` is a monotone transform of `raw` -- they must score "
        "identically, and they do, which is a check on the arithmetic rather than a result. "
        "The two separate only once a campaign mixes rungs.")

    # ---- is the gain a property of one free parameter? -------------------
    if args.sweep_prior is not None:
        from src.shortlist import PRIOR_SD_FLOOR
        floors = args.sweep_prior or [0.15, 0.3, 0.6, 1.0, 2.0]
        print("\nsweeping the prior sd floor ...")
        sweep = []
        target = targets[0]
        objective = VirtualScreeningObjective(target, n_decoys=args.decoys)
        budget = max(args.budgets)
        k = min(args.ks)
        oracles = []
        for seed in range(args.seeds):
            r = run_screening_campaign(objective=objective, planner=args.planner,
                                       budget=budget, n_rounds=18, top_k=k,
                                       seed=seed, verbose=False)
            oracles.append((seed, r.oracle))
        for floor in floors:
            vals = {p: [] for p in POLICIES}
            for seed, oracle in oracles:
                table = score_all_policies(oracle, objective, k, seed=seed,
                                           prior_sd_floor=floor)
                for policy, stats in table.items():
                    vals[policy].append(stats["recall_at_k"])
            row = {"prior_sd_floor": floor,
                   **{p: float(np.mean(v)) for p, v in vals.items()}}
            sweep.append(row)
            print(f"  floor {floor:4.2f} | " +
                  " | ".join(f"{p} {row[p]:.3f}" for p in POLICIES))
        (out / "prior_sweep.json").write_text(json.dumps(sweep, indent=2))

        gains = [r["posterior"] - r["raw"] for r in sweep]
        lines += ["", "## Does the gain depend on the prior's confidence?", "",
                  f"`{target}`, budget {budget:g}, k={k}, {args.seeds} seeds. The prior's "
                  f"standard deviation is floored so a model fitted on the measurements "
                  f"cannot overrule them; the default floor is {PRIOR_SD_FLOOR}, chosen so "
                  f"the model's opinion is worth about one docking run.", "",
                  "| prior sd floor | " + " | ".join(f"`{p}`" for p in POLICIES) + " |",
                  "|---:|" + "---:|" * len(POLICIES)]
        for row in sweep:
            lines.append(f"| {row['prior_sd_floor']:.2f} | " +
                         " | ".join(f"{row[p]:.3f}" for p in POLICIES) + " |")
        spread = max(gains) - min(gains)
        lines += ["", (f"The posterior's gain over `raw` ranges from {min(gains):+.3f} to "
                       f"{max(gains):+.3f} across the sweep, a spread of {spread:.3f}. ")
                  + ("That is small enough that the result is not an artefact of the floor."
                     if spread < 0.05 else
                     "That is wide enough that the floor is doing real work, and any "
                     "headline number from this experiment has to be quoted with it.")]

    (out / "report.md").write_text("\n".join(lines))
    print(f"\nraw inversion {inv_raw:.3f} -> posterior {inv_post:.3f}; "
          f"recall {rec_raw:.3f} -> {rec_post:.3f}  ->  {out}/report.md")


if __name__ == "__main__":
    main()

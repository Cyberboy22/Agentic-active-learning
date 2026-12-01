#!/usr/bin/env python3
"""Do two real scoring functions disagree the way this framework assumes?

This is the experiment that can invalidate the rest of the repository, so it
is worth being precise about what it tests.

`evaluators.py` models every method as a noisy view of one shared truth:
`y = rho*z + sqrt(1-rho^2)*noise`. Under that model a cheap method is a
blurrier copy of an expensive one. Two methods are never right about
*different* compounds; one is simply vaguer about all of them. And under that
model, buying many cheap measurements almost has to beat buying few expensive
ones -- which is exactly what every method-selection experiment here
concluded.

So the conclusion may belong to the model rather than to screening.

Here two published scoring functions -- Vina and Vinardo -- are run over the
**same poses** in the **same pocket**, so their disagreement is whatever the
functional forms actually produce. Then: regress one on the other and try to
predict the residual from the molecule. Independent noise is unpredictable;
systematic bias is not.

Three outcomes, all publishable:

1. **Consistent with the model.** The framework's assumption survives contact
   with two real methods, and the negative results stand as findings about
   screening rather than about the simulator.
2. **Systematic.** The assumption is wrong, and every method-selection result
   in this repository has to be re-read as a property of the noise model. This
   is the outcome that costs the most and is worth the most.
3. **The two methods barely differ at all.** Then the experiment cannot
   distinguish the cases, and that is reported rather than papered over.

Run:
    python experiments/method_disagreement.py --compounds 300
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.disagreement import analyse_disagreement, implied_fidelities  # noqa: E402
from src.docking import SCORING_FUNCTIONS, DockingEngine, Receptor  # noqa: E402
from src.pool import build_pool  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "site" / "data"


def load_smiles(n: int) -> list[str]:
    """Real screening compounds, from the cached MolPAL library if present."""
    from src.real_data import DATASETS, read_scores

    ds = DATASETS["ampc_10k"]
    if ds.path.exists():
        smiles, _ = read_scores(ds.path)
        step = max(1, len(smiles) // n)
        return smiles[::step][:n]
    from src.pool import bundled_decoys
    return bundled_decoys(n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compounds", type=int, default=300)
    ap.add_argument("--conformers", type=int, default=3)
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="examples/method_disagreement")
    args = ap.parse_args()

    smiles = load_smiles(args.compounds)
    print(f"{len(smiles)} compounds, docking with "
          f"{', '.join(sorted(SCORING_FUNCTIONS))} into the 1iep pocket")

    receptor = Receptor.from_pdb(DATA / "1iep_receptor.pdb")
    engines = {}
    for name in sorted(SCORING_FUNCTIONS):
        t0 = time.time()
        engines[name] = DockingEngine.around_ligand(
            receptor, DATA / "1iep_ligand.sdf", scoring=name, box_padding=6.0)
        print(f"  {name}: grid built in {time.time() - t0:.0f}s")

    scores: dict[str, list[float]] = {name: [] for name in engines}
    kept: list[str] = []
    t0 = time.time()
    for i, smi in enumerate(smiles):
        row = {}
        for name, eng in engines.items():
            r = eng.dock(smi, n_conformers=args.conformers, n_starts=args.starts,
                         seed=args.seed)
            row[name] = r.score
        if not all(np.isfinite(v) for v in row.values()):
            continue
        kept.append(smi)
        for name, v in row.items():
            scores[name].append(v)
        if (i + 1) % 25 == 0:
            rate = (time.time() - t0) / (i + 1)
            print(f"  {i + 1}/{len(smiles)} docked  ({rate:.2f} s/compound, "
                  f"{rate * (len(smiles) - i - 1) / 60:.0f} min left)")

    print(f"{len(kept)} compounds docked by both functions in "
          f"{(time.time() - t0) / 60:.1f} min")

    # Scores are energies: lower is better. Flip so higher is better, as
    # everywhere else in this framework.
    a = -np.asarray(scores["vina"], dtype=float)
    b = -np.asarray(scores["vinardo"], dtype=float)
    pool = build_pool(kept)
    features = pool.features

    result = analyse_disagreement(a, b, features, k=25, seed=args.seed)
    implied = implied_fidelities(result["pearson"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(
        {"smiles": kept, "vina": scores["vina"], "vinardo": scores["vinardo"]}, indent=1))
    (out / "analysis.json").write_text(json.dumps({**result, "implied": implied}, indent=2))

    lines = [
        "# Do two real scoring functions disagree the way this framework assumes?",
        "",
        f"{result['n']} real compounds, docked into the ABL1 pocket (PDB 1iep) with "
        f"{args.conformers} conformers and {args.starts} restarts each, scored by two "
        f"published functions over the **same poses**:",
        "",
        f"- **Vina** -- {SCORING_FUNCTIONS['vina']['source']}",
        f"- **Vinardo** -- {SCORING_FUNCTIONS['vinardo']['source']}",
        "",
        "## What the two methods did",
        "",
        "| | |",
        "|---|---:|",
        f"| Pearson correlation | {result['pearson']:.3f} |",
        f"| Spearman (rank) correlation | {result['spearman']:.3f} |",
        f"| Overlap of their top {result['k']} | {result['top_k_overlap']:.2f} |",
        f"| Held-out R² of the residual from molecular features | **{result['residual_r2']:.3f}** |",
        f"| Residual normality (Shapiro p) | {result['residual_normality_p']:.3g} |",
        f"| Residual variance ratio, high vs low fitted | {result['residual_variance_ratio']:.2f} |",
        "",
        "## The test",
        "",
        "Regress Vinardo on Vina, then try to predict what is left over **from the "
        "molecule**. Independent noise cannot be predicted; a systematic bias can. "
        "Held-out rather than in-sample, because in-sample R² is positive for pure "
        "noise given enough features.",
        "",
        f"The threshold for calling it systematic is {result['threshold']:.2f}, set "
        f"above where cross-validated R² on genuine noise fluctuates.",
        "",
        "## Verdict",
        "",
        result["verdict"],
        "",
    ]

    if result["systematic"]:
        lines += [
            "### What this costs",
            "",
            "Every method-selection result in this repository was produced by a "
            "simulator in which this cannot happen. `always_docking` winning on all "
            "twelve landscapes, the portfolio allocator failing to beat an even split, "
            "the late-phase switch answering no -- all of them were measured in a world "
            "where a cheap method is a blurrier copy of an expensive one, and that is "
            "not the world these two scoring functions live in.",
            "",
            "That does not make those results wrong. It makes them results about the "
            "model. The honest statement is: **under a shared-truth noise model, "
            "orchestration does not pay; whether it pays under real systematic "
            "disagreement is now an open question this repository has not answered.**",
            "",
            "The next step is concrete rather than rhetorical: replace the generative "
            "model in `evaluators.py` with empirical resampling from the measured "
            "Vina/Vinardo pairs, and re-run method selection against it. The data for "
            "that is in `scores.json` beside this report.",
        ]
    else:
        lines += [
            "### What this buys",
            "",
            "The framework's central assumption survives contact with two real scoring "
            "functions. The negative results elsewhere in this repository can be read "
            "as findings about screening rather than artefacts of the simulator -- at "
            "least for methods that differ the way these two do.",
            "",
            "The caveat worth keeping: Vina and Vinardo are *reparameterisations of the "
            "same functional form* over identical poses. Two methods that differ more "
            "fundamentally -- docking against a co-folding model, say -- could still "
            "disagree systematically. This result does not extend to them.",
        ]

    lines += [
        "",
        "---",
        "",
        f"Under the shared-truth model, corr(a,b) = rho_a x rho_b, so the observed "
        f"{result['pearson']:.3f} implies fidelities of about "
        f"{implied['symmetric_rho']:.2f} each if the two are equally good. The ladder "
        f"in `cost_models.py` assumes docking around 0.70, which is "
        + ("consistent with this." if abs(implied["symmetric_rho"] - 0.70) < 0.15
           else "not what these two methods show."),
        "",
        "**What this is not.** The engine is the Vina *scoring form* with a rigid-"
        "conformer search, not AutoDock Vina the program. The poses are real and the "
        "functional forms are published, but the numbers are not interchangeable with "
        "Vina's own output.",
    ]

    (out / "report.md").write_text("\n".join(lines))
    print(f"\npearson {result['pearson']:.3f}  spearman {result['spearman']:.3f}  "
          f"top-{result['k']} overlap {result['top_k_overlap']:.2f}")
    print(f"residual R^2 {result['residual_r2']:.3f} -> "
          f"{'SYSTEMATIC' if result['systematic'] else 'consistent with noise'}")
    print(f"-> {out}/report.md")


if __name__ == "__main__":
    main()

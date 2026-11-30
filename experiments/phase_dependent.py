#!/usr/bin/env python3
"""Can an expensive method earn its place late in a campaign?

The method-selection experiment answered "which method for this target" and the
answer, at the cost ratio the literature actually measured, was *docking,
everywhere*. Co-folding at 68 docking runs a compound cannot buy enough
measurements to matter. That question is closed.

This is the question it left open, and it is a better one.

The 2026 benchmarks do not say co-folding is uniformly worse. They say its
accuracy depends on **what it is pointed at**: strong within a congeneric
series (Pearson R around 0.66 on an FEP+ subset, competitive with absolute
binding free energy on OpenFE), weak on a diverse ultra-large hit list (the
ULVSH set: 943 compounds, 427 confirmed binders against 516 non-binders), and
useless at telling one target from another. Classical docking has roughly the
opposite shape -- usable enrichment over a diverse library, poor at ranking
close analogues against each other.

A campaign has phases. It explores broadly, then it refines inside whatever it
found. If the methods have opposite accuracy profiles and the campaign has
opposite phases, there should be a point where switching pays -- and that point
is a *decision an orchestrator can make and a fixed strategy cannot*. If that
is true anywhere, it is here.

So: dock broadly, then spend the tail of the budget co-folding a small, focused
batch of analogues around the best thing found. Against three floors:

* **all docking** -- the strategy that won everything so far;
* **the same switch with the slope turned off** -- the control that matters. It
  isolates whether any gain comes from the phase-dependent fidelity or merely
  from concentrating late spend on analogues, which docking could do too;
* **co-folding throughout** -- what the premise would look like if it were
  simply true.

The experiment can fail in the way that matters: if the switch only wins with
the slope on and loses with it off, the gain is the modelled fidelity response
and not a real orchestration advantage. Both are run, always, and the control
is reported first.

Run:
    python experiments/phase_dependent.py --seeds 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.cost_models import batch_homogeneity, ladder_for  # noqa: E402
from src.evaluators import Evaluator, MultiFidelityOracle  # noqa: E402
from src.metrics import recall_at_tie_aware  # noqa: E402
from src.objectives.screening import VirtualScreeningObjective, target_variants  # noqa: E402
from src.surrogate import make_surrogate  # noqa: E402


def flatten(ladder: list[Evaluator]) -> list[Evaluator]:
    """The same ladder with every fidelity slope set to zero.

    The control. Same costs, same average accuracy, no dependence on what the
    batch looks like.
    """
    return [Evaluator(e.name, e.cost, e.fidelity, e.description, e.confirms,
                      fidelity_slope=0.0) for e in ladder]


def analogues_of(features: np.ndarray, anchor: int, n: int,
                 exclude: set[int]) -> list[int]:
    """The n compounds most similar to `anchor` that have not been measured.

    This is the focused batch: a congeneric-style series around the best thing
    found so far, which is the regime co-folding is reported to be good in.
    """
    d = np.sqrt(((features - features[anchor]) ** 2).sum(axis=1))
    order = np.argsort(d)
    out = []
    for i in order:
        i = int(i)
        if i != anchor and i not in exclude:
            out.append(i)
        if len(out) >= n:
            break
    return out


def run_campaign(objective, ladder, *, budget: float, strategy: str, k: int,
                 seed: int, batch: int = 20, switch_at: float = 0.65,
                 max_rounds: int = 600) -> dict:
    """One campaign under a named strategy. Identical code for all of them."""
    rng = np.random.default_rng(seed)
    oracle = MultiFidelityOracle(objective, ladder, budget=budget, seed=seed)
    rungs = {e.name: e for e in ladder}
    features = objective.pool.features
    n = len(objective.pool)
    rounds = 0
    homogeneities: list[float] = []
    cofold_spend = 0.0
    n_cofolded = 0
    rounds_capped = False

    while True:
        rounds += 1
        if rounds > max_rounds:
            # A round cap that binds before the budget does would silently
            # replace the experiment with a different one -- an earlier version
            # of this script capped at 60 rounds and the switch to the
            # expensive rung never fired at all. `rounds_capped` is reported so
            # that failure cannot happen quietly again.
            rounds_capped = True
            break
        spent_fraction = oracle.ledger.spent / budget
        late = spent_fraction >= switch_at

        if strategy == "all_docking":
            rung = "docking"
        elif strategy == "all_cofolding":
            rung = "cofolding"
        elif strategy in ("switch_late", "switch_late_flat"):
            rung = "cofolding" if late else "docking"
        else:
            raise ValueError(strategy)
        ev = rungs[rung]

        measured = {o.index for o in oracle.observations}
        affordable = oracle.ledger.affordable_count(ev)
        if affordable < 1:
            break
        size = min(batch, affordable, n - len(measured))
        if size < 1:
            break

        if late and strategy in ("switch_late", "switch_late_flat"):
            # Refine: a focused series around the best confirmed compound.
            confirmed = [(o.value, o.index) for o in oracle.observations
                         if rungs[o.evaluator].confirms]
            if confirmed:
                anchor = max(confirmed)[1]
                chosen = analogues_of(features, anchor, size, measured)
            else:
                chosen = [int(i) for i in rng.choice(
                    [i for i in range(n) if i not in measured], size, replace=False)]
        else:
            # Explore: surrogate-guided, spread out.
            pool = [i for i in range(n) if i not in measured]
            if not pool:
                break
            cand = np.array(pool if len(pool) <= 1200 else
                            rng.choice(pool, 1200, replace=False), dtype=int)
            X, y, w = oracle.training_set()
            if len(y) >= 6 and len(np.unique(y)) >= 2:
                model = make_surrogate("random_forest", seed=int(rng.integers(1 << 30)))
                model.fit(X, y, weights=w)
                mean, std = model.predict(features[cand])
                score = mean + 1.0 * std
            else:
                score = rng.normal(size=len(cand))
            chosen = [int(cand[i]) for i in np.argsort(-score)[:size]]

        if not chosen:
            break
        h = batch_homogeneity(features, chosen)
        homogeneities.append(h)
        before = oracle.ledger.spent
        oracle.measure_batch(chosen, ev.name, rounds, h)
        if rung == "cofolding":
            cofold_spend += oracle.ledger.spent - before
            n_cofolded += len(chosen)

    truth = np.asarray(objective.true_values, dtype=float)
    confirming = {name for name, e in oracle.ladder.items() if e.confirms}
    best: dict[int, tuple[float, float]] = {}
    for o in oracle.observations:
        if o.evaluator not in confirming:
            continue
        if o.index not in best or o.value > best[o.index][0]:
            best[o.index] = (o.value, o.fidelity)
    picked = sorted(best, key=lambda i: -best[i][0])[:k]

    return {
        "strategy": strategy, "seed": seed, "budget": budget, "k": k,
        "recall": recall_at_tie_aware(picked, truth, k),
        "cost_spent": round(oracle.ledger.spent, 3),
        "n_confirmed": len(best),
        "n_cofolded": n_cofolded,
        "library_exhausted": len(oracle.observations) >= n,
        "rounds_capped": rounds_capped,
        "budget_used_fraction": round(oracle.ledger.spent / budget, 3),
        "cofold_fraction": round(cofold_spend / max(oracle.ledger.spent, 1e-9), 3),
        "mean_homogeneity": round(float(np.mean(homogeneities)) if homogeneities else 0.0, 4),
        "late_homogeneity": round(
            float(np.mean(homogeneities[int(len(homogeneities) * 0.65):]))
            if homogeneities else 0.0, 4),
    }


STRATEGIES = ["all_docking", "all_cofolding", "switch_late", "switch_late_flat"]


def _cof_cost(price_ratio: float) -> float:
    from src.cost_models import _cofolding_cost
    return _cofolding_cost(price_ratio)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--landscapes", type=int, default=4)
    ap.add_argument("--decoys", type=int, default=1200)
    ap.add_argument("--budget", type=float, default=2000.0)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--switch-at", type=float, default=0.65,
                    help="fraction of budget spent before switching to the expensive rung")
    ap.add_argument("--price-ratios", nargs="+", type=float, default=[1.0, 4.0],
                    help="GPU:CPU price ratios to sweep. This is the disputed number in "
                         "the literature ladder, so the answer is reported against it "
                         "rather than at one value of it.")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--max-rounds", type=int, default=600)
    ap.add_argument("--min-cofolded", type=int, default=5,
                    help="below this many co-folded compounds the comparison is reported "
                         "as inconclusive rather than as a result")
    ap.add_argument("--out", default="examples/phase_dependent")
    ap.add_argument("--reuse", action="store_true",
                    help="rebuild the report from records.json without re-running")
    args = ap.parse_args()

    targets = target_variants(["egfr", "cdk2", "cmet"], 4)[: args.landscapes]
    records: list[dict] = []
    if args.reuse:
        records = json.loads((Path(args.out) / "records.json").read_text())
        targets = sorted({r["target"] for r in records})
        args.price_ratios = sorted({r["price_ratio"] for r in records})
        args.seeds = len({r["seed"] for r in records})
        rungs = {e.name: e for e in ladder_for(targets[0], "literature",
                                               args.price_ratios[0])}
        print(f"reusing {len(records)} records from {args.out}/records.json")

    for price_ratio in ([] if args.reuse else args.price_ratios):
      for target in targets:
        objective = VirtualScreeningObjective(target, n_decoys=args.decoys)
        sloped = ladder_for(target, "literature", price_ratio)
        flat = flatten(sloped)
        rungs = {e.name: e for e in sloped}
        print(f"\n=== {target} @ GPU:CPU {price_ratio:g}  "
              f"docking fid {rungs['docking'].fidelity:.2f} "
              f"(slope {rungs['docking'].fidelity_slope:+.2f}), "
              f"cofolding fid {rungs['cofolding'].fidelity:.2f} "
              f"(slope {rungs['cofolding'].fidelity_slope:+.2f}), "
              f"cost {rungs['cofolding'].cost:.0f}x")
        for strategy in STRATEGIES:
            ladder = flat if strategy.endswith("_flat") else sloped
            for seed in range(args.seeds):
                rec = run_campaign(objective, ladder, budget=args.budget,
                                   strategy=strategy, k=args.k, seed=seed,
                                   switch_at=args.switch_at, batch=args.batch,
                                   max_rounds=args.max_rounds)
                rec["target"] = target
                rec["price_ratio"] = price_ratio
                records.append(rec)
            rows = [r for r in records if r["target"] == target
                    and r["strategy"] == strategy
                    and r["price_ratio"] == price_ratio]
            print(f"  {strategy:20s} recall {np.mean([r['recall'] for r in rows]):.3f} "
                  f"± {np.std([r['recall'] for r in rows]):.3f}  "
                  f"confirmed {np.mean([r['n_confirmed'] for r in rows]):6.1f}  "
                  f"late-homogeneity {np.mean([r['late_homogeneity'] for r in rows]):.3f}  "
                  f"cofolded {np.mean([r['n_cofolded'] for r in rows]):5.1f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        (out / "records.json").write_text(json.dumps(records, indent=2))

    def mean(strategy, metric="recall", target=None, price_ratio=None):
        v = [r[metric] for r in records if r["strategy"] == strategy
             and (target is None or r["target"] == target)
             and (price_ratio is None or r["price_ratio"] == price_ratio)]
        return float(np.mean(v)) if v else float("nan")

    def paired(a, b, price_ratio=None):
        diffs = []
        for r in records:
            if r["strategy"] != a:
                continue
            if price_ratio is not None and r["price_ratio"] != price_ratio:
                continue
            other = next((x for x in records if x["strategy"] == b
                          and x["seed"] == r["seed"] and x["target"] == r["target"]
                          and x["price_ratio"] == r["price_ratio"]), None)
            if other:
                diffs.append(r["recall"] - other["recall"])
        try:
            from scipy.stats import wilcoxon
            pv = float(wilcoxon(diffs).pvalue) if any(d != 0 for d in diffs) else 1.0
        except Exception:  # noqa: BLE001
            pv = float("nan")
        return float(np.mean(diffs)), pv, sum(1 for d in diffs if d > 0), len(diffs)

    exhausted = sum(1 for r in records if r["library_exhausted"])
    capped = sum(1 for r in records if r["rounds_capped"])
    lines = [
        "# Can an expensive method earn its place late in a campaign?",
        "",
        f"{len(targets)} landscapes x {len(STRATEGIES)} strategies x "
        f"{len(args.price_ratios)} GPU:CPU price ratios x {args.seeds} paired seeds. "
        f"Budget {args.budget:g}, library ~{args.decoys}, k={args.k}, "
        f"literature-calibrated ladder. The switch happens once "
        f"{args.switch_at:.0%} of the budget is spent.",
        "",
        "Recall is tie-aware. Every strategy runs through identical code; the only "
        "differences are which rung is chosen when, and whether the ladder's fidelity "
        "slopes are active.",
        "",
    ]
    if capped:
        lines += [f"> **{capped} of {len(records)} runs hit the round cap before spending "
                  f"their budget.** The cap, not the budget, was the binding constraint, "
                  f"so those rows answer a different question than the one asked. Raise "
                  f"`--max-rounds`.", ""]
    if exhausted:
        lines += [f"> **{exhausted} of {len(records)} runs exhausted the library.** Where "
                  f"that happens the budget is not the binding constraint and the "
                  f"comparison measures nothing. Treat those rows as void.", ""]

    any_result = False
    for pr in args.price_ratios:
        cof = mean("switch_late", "n_cofolded", price_ratio=pr)
        vs_dock = paired("switch_late", "all_docking", pr)
        vs_flat = paired("switch_late", "switch_late_flat", pr)
        lines += [f"## GPU:CPU price ratio {pr:g} "
                  f"(co-folding = {_cof_cost(pr):.0f} docking runs)", "",
                  "| strategy | recall | confirmed | co-folded compounds | "
                  "co-folding share of spend | late-batch homogeneity |",
                  "|---|---:|---:|---:|---:|---:|"]
        for st in STRATEGIES:
            lines.append(
                f"| `{st}` | {mean(st, price_ratio=pr):.3f} | "
                f"{mean(st, 'n_confirmed', price_ratio=pr):.0f} | "
                f"{mean(st, 'n_cofolded', price_ratio=pr):.1f} | "
                f"{mean(st, 'cofold_fraction', price_ratio=pr):.2f} | "
                f"{mean(st, 'late_homogeneity', price_ratio=pr):.3f} |")
        lines.append("")

        if cof < args.min_cofolded:
            lines += [f"**Inconclusive at this price.** `switch_late` managed to co-fold "
                      f"only {cof:.1f} compounds on average -- below the {args.min_cofolded} "
                      f"needed for the comparison to mean anything. At "
                      f"{_cof_cost(pr):.0f} docking runs each, the late budget does not "
                      f"buy a batch. That is itself informative: it says the expensive "
                      f"method is not merely worse value here, it is **unusable at this "
                      f"price within this budget**, which no amount of orchestration "
                      f"changes.", ""]
            continue

        any_result = True
        lines += [f"Control first -- `switch_late` against `switch_late_flat`, the "
                  f"identical strategy with the fidelity slopes switched off: "
                  f"**{vs_flat[0]:+.3f}** (won {vs_flat[2]}/{vs_flat[3]}, "
                  f"p = {vs_flat[1]:.3g}).", ""]
        if abs(vs_flat[0]) < 0.01:
            lines += ["The slopes are doing nothing. Whatever this strategy achieves it "
                      "achieves by concentrating late spend on a focused batch, which "
                      "docking could do too. The modelled part of the ladder is not "
                      "carrying the result.", ""]
        elif vs_flat[0] > 0:
            lines += ["The slopes are carrying part of the result -- and they are the "
                      "modelled, uncited part of the ladder. So this much of the gain "
                      "below rests on a modelling choice, and should be read as the "
                      "hypothesis the ladder encodes rather than as evidence for it.", ""]
        else:
            lines += ["Turning the slopes *off* helped, which is the opposite of what the "
                      "ladder encodes. Worth understanding before anything else here is "
                      "believed.", ""]

        lines += [f"Result -- `switch_late` against `all_docking`: **{vs_dock[0]:+.3f}** "
                  f"(won {vs_dock[2]}/{vs_dock[3]}, p = {vs_dock[1]:.3g}).", ""]
        if vs_dock[0] > 0.01 and vs_dock[1] < 0.05 and vs_flat[0] > 0.01:
            lines += ["**The premise wins here, conditionally.** Switching to the expensive "
                      "method for a focused late batch beats docking throughout, and the "
                      "control says the fidelity slopes are part of why. Since those slopes "
                      "are modelled, this says: *if* co-folding behaves on a congeneric "
                      "series the way the 2026 benchmarks report, there is a phase where an "
                      "orchestrator beats any fixed method. It does not establish that it "
                      "does. Testing that needs two real methods scored on the same "
                      "compounds.", ""]
        elif vs_dock[0] > 0.01 and vs_dock[1] < 0.05:
            lines += ["**Switching late beats docking throughout -- and not because of the "
                      "slopes.** The control says the gain comes from concentrating late "
                      "spend on a focused batch. That is a *scheduling* decision, not a "
                      "method-selection one: the orchestrator's job is deciding when to "
                      "stop exploring, and which method it switches to may not matter. "
                      "Cheaper and more robust than the premise predicted.", ""]
        elif vs_dock[1] < 0.05 and vs_dock[0] > 0:
            # Significant and trivial at once. A Wilcoxon over mostly-ties can
            # return a small p for an effect too small to act on, and quoting
            # the p without the size would be the more flattering half of the
            # truth. Both go in the sentence.
            lines += [f"**Statistically yes, practically no.** The difference is "
                      f"{vs_dock[0]:+.3f} with p = {vs_dock[1]:.3g} -- significant, and far "
                      f"below the 0.01 recall this report treats as material. It won only "
                      f"{vs_dock[2]} of {vs_dock[3]} paired runs; the rest are ties, which "
                      f"is what lets a signed-rank test find significance in an effect "
                      f"this small. Nobody would change how they spend a budget for "
                      f"{vs_dock[0]:.3f} recall. Reported as a null.", ""]
        else:
            lines += [f"**No.** Switching late does not beat docking throughout "
                      f"({vs_dock[0]:+.3f}, p = {vs_dock[1]:.3g}). Even where the expensive "
                      f"method is at its strongest and the batch is as focused as the "
                      f"campaign can make it, the compounds it cannot afford to measure "
                      f"outweigh the accuracy it buys.", ""]

    lines += ["## Per landscape", "",
              "| target | price | " + " | ".join(f"`{s}`" for s in STRATEGIES) + " |",
              "|---|---:|" + "---:|" * len(STRATEGIES)]
    for pr in args.price_ratios:
        for t in targets:
            lines.append(f"| {t} | {pr:g} | " + " | ".join(
                f"{mean(s, target=t, price_ratio=pr):.3f}" for s in STRATEGIES) + " |")

    if not any_result:
        lines += ["", "## Reading", "",
                  "At every price tested the expensive method could not buy a usable batch "
                  "inside the budget, so the phase question could not be answered rather "
                  "than being answered negatively. The honest conclusion is about the "
                  "budget, not the premise: **the regime where co-folding might pay for "
                  "itself needs a budget large enough to co-fold tens of compounds after "
                  "docking has done its work** -- which, at the measured prices, means a "
                  "campaign an order of magnitude larger than the ones run here."]

    lines += ["", "---", "",
              "**What this rests on.** Costs in the literature ladder are measured and "
              "cited. The fidelity *slopes* are not: nobody has published accuracy as a "
              "function of batch homogeneity, and they interpolate between endpoints "
              "measured on different benchmarks. That is why `switch_late_flat` exists and "
              "why it is reported before the headline rather than after it."]

    (out / "report.md").write_text("\n".join(lines))
    for pr in args.price_ratios:
        d = paired("switch_late", "all_docking", pr)
        f = paired("switch_late", "switch_late_flat", pr)
        print(f"  price {pr:g}: vs all_docking {d[0]:+.3f} (p={d[1]:.3g}), "
              f"vs flat control {f[0]:+.3f}, "
              f"cofolded {mean('switch_late', 'n_cofolded', price_ratio=pr):.1f}")
    print(f"-> {out}/report.md")


if __name__ == "__main__":
    main()

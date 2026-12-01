# Do two real scoring functions disagree the way this framework assumes?

500 real compounds, docked into the ABL1 pocket (PDB 1iep) with 3 conformers and 8 restarts each, scored by two published functions over the **same poses**:

- **Vina** -- Trott & Olson, J Comput Chem 31 (2010) 455-461
- **Vinardo** -- Quiroga & Villarreal, PLoS ONE 11 (2016) e0155183

## What the two methods did

| | |
|---|---:|
| Pearson correlation | 0.793 |
| Spearman (rank) correlation | 0.767 |
| Overlap of their top 25 | 0.76 |
| Held-out R² of the residual from molecular features | **0.023** |
| Residual normality (Shapiro p) | 2.37e-08 |
| Residual variance ratio, high vs low fitted | 1.07 |

## The test

Regress Vinardo on Vina, then try to predict what is left over **from the molecule**. Independent noise cannot be predicted; a systematic bias can. Held-out rather than in-sample, because in-sample R² is positive for pure noise given enough features.

The threshold for calling it systematic is 0.10, set above where cross-validated R² on genuine noise fluctuates.

## Verdict

The disagreement is consistent with independent noise around a shared signal: molecular features predict the residual with a held-out R^2 of 0.023, which is no better than predicting its mean. On this evidence the model in evaluators.py is an adequate description of how these two methods differ.

### What this buys

The framework's central assumption survives contact with two real scoring functions. The negative results elsewhere in this repository can be read as findings about screening rather than artefacts of the simulator -- at least for methods that differ the way these two do.

The caveat worth keeping: Vina and Vinardo are *reparameterisations of the same functional form* over identical poses. Two methods that differ more fundamentally -- docking against a co-folding model, say -- could still disagree systematically. This result does not extend to them.

---

Under the shared-truth model, corr(a,b) = rho_a x rho_b, so the observed 0.793 implies fidelities of about 0.89 each if the two are equally good. The ladder in `cost_models.py` assumes docking around 0.70, which is not what these two methods show.

**What this is not.** The engine is the Vina *scoring form* with a rigid-conformer search, not AutoDock Vina the program. The poses are real and the functional forms are published, but the numbers are not interchangeable with Vina's own output.
---

## The stronger test: a method from a different class

Vina and Vinardo are reparameterisations of the *same* functional form over the
*same* poses. That is the weakest possible test of the assumption -- two methods
that similar almost have to look like noisy copies of each other. So a third
method was added from a different class entirely: 2D Morgan-fingerprint similarity
to the known binder. No pocket, no pose, no physics -- which is what a cheap
retrieval rung actually is.

| method A | method B | relationship | Pearson | Spearman | top-25 overlap | residual R² | verdict |
|---|---|---|---:|---:|---:|---:|---|
| Vina | Vinardo | reparameterisations of one scoring form, identical poses | +0.793 | +0.767 | 0.76 | **0.023** | noise-like |
| Vina | 2D similarity | structure-based vs ligand-based | +0.179 | +0.131 | 0.16 | **0.090** | noise-like |
| Vinardo | 2D similarity | structure-based vs ligand-based | +0.168 | +0.138 | 0.20 | **0.106** | systematic |

### What this actually shows

**The disagreement becomes more systematic as the methods become less alike.**
0.023 between two tunings of one scoring form; 0.090 and 0.106 between a
structure-based score and a ligand-based one. That gradient is the finding, and it
is in the direction the criticism predicted.

**It is not a clean verdict, and should not be reported as one.** The two
cross-class comparisons sit at 0.090 and 0.106 against a threshold of 0.10. The
binary call flips on a hair, and two measurements either side of a line chosen in
advance are not strong evidence for either answer. What survives is the ordering,
not the labels.

### So what does this mean for the rest of the repository

The honest reading, in three parts:

1. **For methods that differ the way Vina and Vinardo differ, `evaluators.py` is an
   adequate model.** Results comparing rungs of similar type -- two docking
   protocols, two scoring functions -- can be read as findings rather than
   artefacts.
2. **For methods that differ the way docking and retrieval differ, the model is
   doubtful.** The evaluator ladder spans exactly that range: `retrieval` at one
   end and `assay` at the other. Those are not reparameterisations of each other,
   and the shared-truth assumption is least safe exactly where the ladder is most
   interesting.
3. **So the headline negative -- `always_docking` beats every adaptive strategy --
   is weakened but not overturned.** It was measured across a ladder spanning
   method classes, under an assumption that looks increasingly wrong across
   classes. That does not make the opposite true. It means the result is less
   settled than it reads, and the way to settle it is to stop generating cheap
   rungs and measure them, as the 2D-similarity rung here was measured.

The data for that is in `scores.json` and `three_methods.json`: three real methods
over 500 real compounds, enough to resample an empirical ladder instead of
generating one.

**One limitation worth stating plainly.** 2D similarity to a known binder is a real
method and a weak one -- it correlates with docking at about 0.17. Some of the
structure in its residual may be the structure of *being a bad method* rather than
of being a different one. A strong method from a different class -- a trained
affinity model, or co-folding -- would test this properly, and neither was
reachable here.
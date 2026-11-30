"""Measured docking scores, so the benchmark stops being a simulation.

Every landscape in this framework until now came from `affinity_model` in
`objectives/screening.py` -- a documented function of descriptors and chemotype
similarity. It was honest about being a model, and every result carried the
asterisk: *this is not a prediction about any compound*.

This module removes the asterisk. It loads **real AutoDock Vina scores** from
the dataset published with MolPAL (Graff, Shakhnovich & Coley, *Chemical
Science* 2021) -- subsets of the Enamine screening library docked against AmpC
beta-lactamase, the campaign that paper used to show pool-based active learning
recovers most of the top compounds while docking a fraction of the library.

Why this dataset in particular
------------------------------
Three reasons, in order of how much they matter.

1. **The scores were produced by a docking engine, not by a model of one.**
   Every irregularity a real scoring function has -- the flat regions, the
   ties, the cluster of compounds pinned at the extreme -- is present, and
   those irregularities are exactly what an active-learning method has to cope
   with. A smooth synthetic landscape is kinder than reality in ways that are
   difficult to anticipate.

2. **It is the reference point this project already cites.** MolPAL is named in
   the background reading as the published proof that "which compound to score
   next" works at scale. Running on its data makes the comparison direct rather
   than analogical.

3. **It is reachable.** That is not a scientific reason, and it is a real one.
   LIT-PCBA, DOCKSTRING's matrix, MF-PCBA and ULVSH are all better suited to
   parts of this framework -- MF-PCBA especially, since its primary screen and
   confirmatory dose-response are a genuine two-rung fidelity ladder rather
   than a simulated one. None of them could be downloaded from this
   environment. `from_score_table` already loads any of them from a local file,
   so the path is open; it is just not taken here.

What is still simulated
-----------------------
Being exact about this matters more than the result.

The *values* are measured. The **multi-fidelity ladder is not**: there is one
column of Vina scores in this dataset, so the cheap rungs are still generated
by degrading those scores with the documented noise model in `evaluators.py`.
That means:

* Experiments about **which compound to measure next**, about **how a shortlist
  is ranked**, and about **what a budget buys** now run against a real
  objective, because they only need one true value per compound. These results
  stand on their own.
* Experiments about **choosing between methods** still rest on a simulated
  disagreement between rungs, because the dataset contains no second method to
  disagree with. Running `method_selection` on this data would look more real
  without being more real, which is worse than not running it.

So this module is used where it changes the answer and not where it would only
change the appearance of one.
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Where downloaded data is cached. Kept out of the package directory so a
#: checkout stays small and nothing here is ever committed by accident.
CACHE = Path(__file__).resolve().parent.parent / "data" / "real"

_BASE = "https://raw.githubusercontent.com/coleygroup/molpal/main/data"


@dataclass(frozen=True)
class RealDataset:
    """One published table of measured scores."""

    key: str
    filename: str
    url: str
    n_compounds: int
    target: str
    method: str
    units: str
    higher_is_better: bool
    citation: str
    note: str = ""

    @property
    def path(self) -> Path:
        return CACHE / self.filename

    def as_dict(self) -> dict:
        return {"key": self.key, "target": self.target, "method": self.method,
                "n_compounds": self.n_compounds, "units": self.units,
                "higher_is_better": self.higher_is_better,
                "citation": self.citation, "url": self.url}


DATASETS: dict[str, RealDataset] = {
    "ampc_10k": RealDataset(
        key="ampc_10k",
        filename="Enamine10k_scores.csv.gz",
        url=f"{_BASE}/Enamine10k_scores.csv.gz",
        n_compounds=10449,
        target="AmpC beta-lactamase",
        method="AutoDock Vina",
        units="kcal/mol (more negative is better)",
        higher_is_better=False,
        citation=("Graff, Shakhnovich & Coley, 'Accelerating high-throughput virtual "
                  "screening through molecular pool-based active learning', "
                  "Chemical Science 12 (2021) 7866-7881"),
        note="A 10k subset of the Enamine screening library.",
    ),
    "ampc_50k": RealDataset(
        key="ampc_50k",
        filename="Enamine50k_scores.csv.gz",
        url=f"{_BASE}/Enamine50k_scores.csv.gz",
        n_compounds=49706,
        target="AmpC beta-lactamase",
        method="AutoDock Vina",
        units="kcal/mol (more negative is better)",
        higher_is_better=False,
        citation=("Graff, Shakhnovich & Coley, Chemical Science 12 (2021) 7866-7881"),
        note="A 50k subset; the same campaign as ampc_10k at five times the size.",
    ),
}


def fetch(key: str, *, force: bool = False, cache_dir: Path | None = None) -> Path:
    """Download a dataset if it is not already cached. Returns its path."""
    if key not in DATASETS:
        raise ValueError(f"unknown dataset {key!r}; choose from {sorted(DATASETS)}")
    ds = DATASETS[key]
    target_dir = Path(cache_dir) if cache_dir else CACHE
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / ds.filename
    if path.exists() and not force:
        return path
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(ds.url, timeout=120) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    tmp.replace(path)
    return path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_scores(path: Path, *, max_rows: int | None = None
                ) -> tuple[list[str], np.ndarray]:
    """Read a gzipped `smiles,score` table. Returns SMILES and raw scores.

    Rows whose score will not parse are skipped rather than guessed at -- a
    missing docking score is a compound that failed to dock, which is
    information, but it is not a value and must not become one.
    """
    smiles: list[str] = []
    scores: list[float] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        header = fh.readline().strip().split(",")
        try:
            i_smi, i_score = header.index("smiles"), header.index("score")
        except ValueError as exc:
            raise ValueError(f"{path} is not a smiles,score table: {header}") from exc
        for line in fh:
            parts = line.rstrip("\n").split(",")
            if len(parts) <= max(i_smi, i_score):
                continue
            try:
                value = float(parts[i_score])
            except ValueError:
                continue
            smiles.append(parts[i_smi])
            scores.append(value)
            if max_rows and len(smiles) >= max_rows:
                break
    return smiles, np.asarray(scores, dtype=float)


def load_objective(key: str = "ampc_10k", *, n_compounds: int | None = 4000,
                   features: str = "descriptors", seed: int = 0,
                   cache_dir: Path | None = None):
    """A `PoolObjective` whose true values are measured docking scores.

    Subsampling, when asked for, is **stratified by score** rather than random.
    A uniform sample of a docking library is mostly mediocre compounds and would
    quietly change what "the true top 50" means; stratifying keeps the shape of
    the score distribution, including its tail, which is the part every metric
    here is about.
    """
    from .objective import PoolObjective
    from .pool import build_pool

    ds = DATASETS[key]
    path = fetch(key, cache_dir=cache_dir)
    smiles, raw = read_scores(path)

    # Vina scores are more-negative-is-better; flip so that larger is better
    # everywhere in this framework, as `from_score_table` does.
    values = raw if ds.higher_is_better else -raw

    if n_compounds and n_compounds < len(smiles):
        order = np.argsort(-values)
        # Take every m-th compound along the sorted score axis, which preserves
        # the distribution and keeps the top of it intact.
        step = len(order) / float(n_compounds)
        picks = np.unique(np.floor(np.arange(n_compounds) * step).astype(int))
        idx = order[picks]
        smiles = [smiles[i] for i in idx]
        values = values[idx]

    pool = build_pool(smiles, features=features)
    kept = dict(zip(smiles, values))
    aligned = np.array([kept[s] for s in pool.smiles], dtype=float)
    obj = PoolObjective(pool, aligned, name=f"real:{key}")
    # Carry the provenance on the objective so any report built from it can say
    # where its numbers came from without being told separately.
    obj.provenance = ds.as_dict()  # type: ignore[attr-defined]
    return obj


def describe(key: str) -> str:
    ds = DATASETS[key]
    return (f"{ds.key}: {ds.n_compounds} compounds, {ds.method} against "
            f"{ds.target}, {ds.units}. {ds.citation}")

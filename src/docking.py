"""A real docking engine: real coordinates, a real pocket, a real pose search.

Everything else in this repository measures through `evaluators.py`, which
takes a true value and adds Gaussian noise. That is a *model* of measurement.
It was always labelled as one, but it leaves the central claim of the project
-- that an agent can usefully orchestrate docking methods -- resting on
orchestration of a noise model.

This module removes that. It is a Python port of the engine already in
`viewer/dock.js`, which does genuine structure-based docking: a precomputed
energy grid over a search box, RDKit conformers as rigid bodies, Monte-Carlo
restarts with local refinement, and the published empirical functional form.

Honest about what it is
-----------------------
This is **not** AutoDock Vina the program. It is the Vina *scoring form* --
two gaussians, a repulsion term, a hydrophobic term and a directional-free
hydrogen-bond term over surface distances -- with the published weights, and a
simpler search. Specifically:

* the ligand is rigid within a conformer. Torsional flexibility is approximated
  by docking several RDKit conformers and keeping the best, which is weaker
  than Vina's torsional search;
* the receptor is rigid, as in Vina;
* hydrogens are implicit in the atom types, as in Vina.

So the numbers here are not interchangeable with Vina's. What matters is that
they are produced from coordinates by a physical model, which means two
different scoring functions over the same poses disagree **systematically** --
the way real methods do -- rather than by independent noise around a shared
truth. That difference is the entire reason this module exists, and
`experiments/method_disagreement.py` measures it rather than assuming it.

The engine is validated the way a docking engine has to be: by taking a ligand
out of a crystal structure and making it find its own position again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Van der Waals radii for surface distances, in angstroms.
RADII = {"C": 1.9, "N": 1.8, "O": 1.7, "S": 2.0, "P": 2.1,
         "F": 1.5, "CL": 1.8, "BR": 2.0, "I": 2.2}
HYDROPHOBIC = frozenset({"C", "F", "CL", "BR", "I"})
POLAR = frozenset({"N", "O"})

CUTOFF = 8.0
SPACING = 0.45

#: Two published scoring functions.
#:
#: `vina` is the original (Trott & Olson 2010). `vinardo` is a reparameterised
#: form (Quiroga & Villarreal, PLoS ONE 2016) that drops the second gaussian,
#: widens the first, and reweights the hydrophobic and hydrogen-bond terms.
#:
#: They are included together on purpose. Two scoring functions over the *same*
#: poses differ by their functional form, not by a random draw -- which is
#: exactly the kind of disagreement `evaluators.py` assumes does not exist.
SCORING_FUNCTIONS: dict[str, dict] = {
    "vina": {
        "gauss1": -0.0356, "gauss1_width": 0.5,
        "gauss2": -0.00516, "gauss2_offset": 3.0, "gauss2_width": 2.0,
        "repulsion": 0.840,
        "hydrophobic": -0.0351, "hydrophobic_good": 0.5, "hydrophobic_bad": 1.5,
        "hbond": -0.587, "hbond_good": -0.7,
        "source": "Trott & Olson, J Comput Chem 31 (2010) 455-461",
    },
    "vinardo": {
        "gauss1": -0.045, "gauss1_width": 0.8,
        "gauss2": 0.0, "gauss2_offset": 3.0, "gauss2_width": 2.0,
        "repulsion": 0.8,
        "hydrophobic": -0.035, "hydrophobic_good": 0.0, "hydrophobic_bad": 2.5,
        "hbond": -0.600, "hbond_good": -0.6,
        "source": "Quiroga & Villarreal, PLoS ONE 11 (2016) e0155183",
    },
}


def element_of(symbol: str) -> str:
    e = (symbol or "C").upper()
    return e if e in RADII else "C"


def pair_energy(d: float, lig_el: str, prot_el: str, scoring: str = "vina") -> float:
    """Energy between one ligand atom and one receptor atom, by *surface* distance.

    `d` is the centre distance minus the two van der Waals radii, so d=0 means
    the surfaces touch and d<0 means they overlap.
    """
    w = SCORING_FUNCTIONS[scoring]
    lig_el, prot_el = element_of(lig_el), element_of(prot_el)
    e = w["gauss1"] * math.exp(-((d / w["gauss1_width"]) ** 2))
    if w["gauss2"]:
        e += w["gauss2"] * math.exp(-(((d - w["gauss2_offset"]) / w["gauss2_width"]) ** 2))
    if d < 0:
        e += w["repulsion"] * d * d
    if lig_el in HYDROPHOBIC and prot_el in HYDROPHOBIC:
        good, bad = w["hydrophobic_good"], w["hydrophobic_bad"]
        h = 1.0 if d < good else (0.0 if d > bad else (bad - d) / (bad - good))
        e += w["hydrophobic"] * h
    if lig_el in POLAR and prot_el in POLAR:
        good = w["hbond_good"]
        hb = 1.0 if d < good else (0.0 if d > 0 else d / good)
        e += w["hbond"] * hb
    return e


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square deviation between two sets of coordinates, in place.

    No superposition: a docked pose is compared to the crystal pose in the
    receptor's own frame, because moving it to fit would be answering a
    different question.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


# --------------------------------------------------------------------------


@dataclass
class Receptor:
    coords: np.ndarray
    elements: list[str]

    @classmethod
    def from_pdb(cls, path: str | Path) -> Receptor:
        xyz, els = [], []
        with open(path) as fh:
            for line in fh:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                sym = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
                if sym == "H":
                    continue
                xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
                els.append(element_of(sym))
        if not xyz:
            raise ValueError(f"no heavy atoms parsed from {path}")
        return cls(np.asarray(xyz, dtype=float), els)


def read_sdf(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Heavy-atom coordinates and elements from a V2000 SDF."""
    lines = Path(path).read_text().splitlines()
    counts = lines[3]
    n_atoms = int(counts[0:3])
    xyz, els = [], []
    for line in lines[4:4 + n_atoms]:
        sym = line[31:34].strip().upper()
        if sym == "H":
            continue
        xyz.append((float(line[0:10]), float(line[10:20]), float(line[20:30])))
        els.append(element_of(sym))
    return np.asarray(xyz, dtype=float), els


def conformers_from_smiles(smiles: str, n_conformers: int = 8, seed: int = 0
                           ) -> list[tuple[np.ndarray, list[str]]]:
    """Real 3D conformers, heavy atoms only.

    Torsional flexibility is handled here rather than in the search: several
    conformers are generated and each is docked as a rigid body. That is
    weaker than a torsional search and it is the engine's main simplification.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed) + 1
    params.pruneRmsThresh = 0.5
    if AllChem.EmbedMultipleConfs(mol, numConfs=max(1, n_conformers), params=params) == -1:
        return []
    try:
        AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=200)
    except Exception:  # noqa: BLE001 - force field may not cover every element
        pass
    mol = Chem.RemoveHs(mol)
    els = [element_of(a.GetSymbol()) for a in mol.GetAtoms()]
    out = []
    for conf in mol.GetConformers():
        out.append((np.asarray(conf.GetPositions(), dtype=float), els))
    return out


@dataclass
class DockResult:
    score: float
    coords: np.ndarray | None
    elements: list[str] = field(default_factory=list)
    rmsd: float | None = None
    n_poses_evaluated: int = 0
    scoring: str = "vina"

    def as_dict(self) -> dict:
        return {"score": round(self.score, 4), "rmsd": self.rmsd,
                "n_poses_evaluated": self.n_poses_evaluated, "scoring": self.scoring}


class DockingEngine:
    """Grid-based rigid-conformer docking into one pocket."""

    def __init__(self, receptor: Receptor, center: np.ndarray, box_size: float,
                 scoring: str = "vina", crystal: tuple | None = None):
        if scoring not in SCORING_FUNCTIONS:
            raise ValueError(f"unknown scoring function {scoring!r}")
        self.receptor = receptor
        self.center = np.asarray(center, dtype=float)
        self.box_size = float(box_size)
        self.scoring = scoring
        self._crystal = crystal
        self._grids: dict[str, np.ndarray] = {}
        self._origin = self.center - self.box_size / 2.0
        self._n = int(self.box_size / SPACING) + 1
        self._build_grids()

    # -- construction ------------------------------------------------------

    @classmethod
    def around_ligand(cls, receptor: Receptor, ligand_sdf: str | Path,
                      scoring: str = "vina", box_padding: float = 6.0) -> DockingEngine:
        """Box the pocket around a known ligand -- the usual way a site is defined."""
        xyz, els = read_sdf(ligand_sdf)
        center = xyz.mean(axis=0)
        extent = float((xyz.max(axis=0) - xyz.min(axis=0)).max())
        return cls(receptor, center, extent + 2 * box_padding, scoring, (xyz, els))

    def crystal_ligand(self) -> tuple[np.ndarray, list[str]]:
        if self._crystal is None:
            raise ValueError("this engine was not built around a crystal ligand")
        return self._crystal

    # -- the grid ----------------------------------------------------------

    def _build_grids(self) -> None:
        """One energy grid per ligand element type over the search box.

        This is what makes the search affordable: scoring a pose costs one
        trilinear interpolation per atom instead of a sweep over the receptor.

        Built through a KD-tree over receptor atoms. The naive version -- a
        full grid-by-atom distance matrix -- is about 1.7 billion pair
        evaluations for a box this size and simply does not finish. Almost all
        of those pairs are beyond the 8 A cutoff and contribute nothing, so
        only the neighbours within it are visited, and all nine element types
        are accumulated in the same pass because they share the distance and
        differ only by radius.
        """
        from scipy.spatial import cKDTree

        n, origin = self._n, self._origin
        axis = [origin[i] + np.arange(n) * SPACING for i in range(3)]
        gx, gy, gz = np.meshgrid(*axis, indexing="ij")
        points = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

        reach = self.box_size / 2.0 + CUTOFF + 2.5
        near = np.abs(self.receptor.coords - self.center).max(axis=1) <= reach
        rcoords = self.receptor.coords[near]
        rels = [e for e, keep in zip(self.receptor.elements, near) if keep]
        rrad = np.array([RADII[e] for e in rels])
        rhydro = np.array([e in HYDROPHOBIC for e in rels])
        rpolar = np.array([e in POLAR for e in rels])

        w = SCORING_FUNCTIONS[self.scoring]
        types = sorted(RADII)
        trad = np.array([RADII[t] for t in types])
        thydro = np.array([t in HYDROPHOBIC for t in types])
        tpolar = np.array([t in POLAR for t in types])
        acc = np.zeros((len(points), len(types)))

        tree = cKDTree(rcoords)
        pairs = tree.query_ball_point(points, CUTOFF, workers=-1)
        # Flatten to two index arrays so the whole thing is one vectorised pass.
        counts = np.fromiter((len(p) for p in pairs), dtype=int, count=len(pairs))
        gi = np.repeat(np.arange(len(points)), counts)
        ai = np.concatenate([np.asarray(p, dtype=int) for p in pairs if p]) \
            if counts.sum() else np.zeros(0, dtype=int)

        block = 400_000
        for lo in range(0, len(gi), block):
            g, a = gi[lo:lo + block], ai[lo:lo + block]
            dist = np.linalg.norm(points[g] - rcoords[a], axis=1)
            # (pairs, types): the same distance, one surface distance per type.
            d = dist[:, None] - (trad[None, :] + rrad[a][:, None])
            e = w["gauss1"] * np.exp(-((d / w["gauss1_width"]) ** 2))
            if w["gauss2"]:
                e += w["gauss2"] * np.exp(
                    -(((d - w["gauss2_offset"]) / w["gauss2_width"]) ** 2))
            e += np.where(d < 0, w["repulsion"] * d * d, 0.0)

            good, bad = w["hydrophobic_good"], w["hydrophobic_bad"]
            h = np.clip((bad - d) / (bad - good), 0.0, 1.0)
            e += np.where(thydro[None, :] & rhydro[a][:, None], w["hydrophobic"] * h, 0.0)

            hg = w["hbond_good"]
            hb = np.where(d > 0, 0.0, np.clip(d / hg, 0.0, 1.0))
            e += np.where(tpolar[None, :] & rpolar[a][:, None], w["hbond"] * hb, 0.0)

            np.add.at(acc, g, e)

        for ti, t in enumerate(types):
            self._grids[t] = acc[:, ti].reshape(n, n, n)

    def _interpolate(self, coords: np.ndarray, elements: list[str]) -> np.ndarray:
        """Trilinear lookup. Atoms outside the box get a large penalty."""
        rel = (coords - self._origin) / SPACING
        out = np.zeros(len(coords))
        n = self._n
        for i, (p, el) in enumerate(zip(rel, elements)):
            if np.any(p < 0) or np.any(p > n - 2):
                out[i] = 10.0      # left the box: heavily penalised, not an error
                continue
            i0 = np.floor(p).astype(int)
            f = p - i0
            g = self._grids[element_of(el)]
            c = 0.0
            for dx in (0, 1):
                wx = f[0] if dx else 1 - f[0]
                for dy in (0, 1):
                    wy = f[1] if dy else 1 - f[1]
                    for dz in (0, 1):
                        wz = f[2] if dz else 1 - f[2]
                        c += wx * wy * wz * g[i0[0] + dx, i0[1] + dy, i0[2] + dz]
            out[i] = c
        return out

    # -- scoring and search ------------------------------------------------

    def score_pose(self, coords: np.ndarray, elements: list[str]) -> float:
        return float(self._interpolate(np.asarray(coords, dtype=float), elements).sum())

    @staticmethod
    def _rotate(coords: np.ndarray, q: np.ndarray) -> np.ndarray:
        q = q / (np.linalg.norm(q) or 1.0)
        w, x, y, z = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        return coords @ R.T

    def _search(self, local: np.ndarray, elements: list[str], n_starts: int,
                rng: np.random.Generator) -> tuple[float, np.ndarray, int]:
        """Monte-Carlo restarts with local refinement, as in `dock.js`."""
        best_score, best_coords, evaluated = float("inf"), None, 0
        half = self.box_size / 2.0 - 2.0
        for _ in range(n_starts):
            q = rng.normal(size=4)
            t = self.center + rng.uniform(-half * 0.5, half * 0.5, size=3)
            cur = self.score_pose(self._rotate(local, q) + t, elements)
            evaluated += 1
            # 60 steps with this decay shrank the step to ~0.1 A before the
            # pose had converged: the search reached ~1.2 A RMSD but scored far
            # worse than the crystal pose, which is the signature of stopping
            # early rather than of a bad scoring function.
            step_t, step_q = 1.5, 0.4
            for _ in range(240):
                nq = q + rng.normal(scale=step_q, size=4)
                nt = t + rng.normal(scale=step_t, size=3)
                if np.any(np.abs(nt - self.center) > half):
                    continue
                s = self.score_pose(self._rotate(local, nq) + nt, elements)
                evaluated += 1
                if s < cur:
                    cur, q, t = s, nq, nt
                else:
                    step_t = max(step_t * 0.985, 0.08)
                    step_q = max(step_q * 0.985, 0.02)
            if cur < best_score:
                best_score = cur
                best_coords = self._rotate(local, q) + t
        return best_score, best_coords, evaluated

    def dock(self, smiles: str, n_conformers: int = 4, n_starts: int = 8,
             seed: int = 0) -> DockResult:
        confs = conformers_from_smiles(smiles, n_conformers, seed)
        if not confs:
            return DockResult(float("inf"), None, [], None, 0, self.scoring)
        rng = np.random.default_rng(seed)
        best = DockResult(float("inf"), None, [], None, 0, self.scoring)
        for coords, elements in confs:
            local = coords - coords.mean(axis=0)
            score, pose, evaluated = self._search(local, elements, n_starts, rng)
            best.n_poses_evaluated += evaluated
            if score < best.score:
                best.score, best.coords, best.elements = score, pose, elements
        return best

    def redock_crystal_ligand(self, n_starts: int = 24, seed: int = 0) -> DockResult:
        """The honest validation: remove the known ligand, find it again.

        The crystal conformer is kept and only its position and orientation are
        searched, which is the standard rigid redocking test. Nothing about
        where it belongs is given to the search.
        """
        native, elements = self.crystal_ligand()
        local = native - native.mean(axis=0)
        rng = np.random.default_rng(seed)
        score, pose, evaluated = self._search(local, elements, n_starts, rng)
        return DockResult(score, pose, elements,
                          rmsd(pose, native) if pose is not None else None,
                          evaluated, self.scoring)

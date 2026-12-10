"""Backbone geometry quality: steric clashes, chain breaks, peptide-bond planarity.

Coordinate-only metrics, needing no force field, side chains or external binary. Plain
functions rather than the ``X_Score`` / ``Parallel_X_Score`` classes used elsewhere in
this module: these are stateless and already vectorised over the batch.

Atoms are located through the per-residue index arrays in ``PDBData.indices``, so any
selection containing N, CA, C and O works. Scoring covers the backbone subset.

Units: coordinates ``[B, n_atoms, 3]`` in Angstrom; distances are reported in Angstrom,
angles in degrees, clashes per 1000 backbone atoms.
"""
import numpy as np
import torch

from .backbone import BACKBONE, as_tensor, backbone_view, check_indices, torsions

#: van der Waals radii in Angstrom, matching ``biobox`` ``mol.knowledge['atom_vdw']``
VDW = {"H": 1.20, "N": 1.55, "C": 1.70, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90}
#: interpenetration (Angstrom) at or beyond which a contact counts as a clash
CLASH_OVERLAP = 0.4
#: CA-CA distance (Angstrom) above which the virtual bond is called broken
CA_BREAK = 4.2
#: ``|omega|`` deviation from 180 deg above which a peptide is called non-planar
OMEGA_NONPLANAR = 30.0

_BONDED_CACHE = {}


def _element(name):
    """Element symbol from a PDB atom name."""
    n = str(name).strip().upper()
    return n[:2] if n[:2] in VDW and len(n) > 1 and not n[1].isdigit() else n[:1]


def _backbone_radii():
    """Radii for one residue's N, CA, C, O, tiled by the caller."""
    return np.array([VDW[_element(n)] for n in BACKBONE])


def bonded_mask(n_backbone, max_sep=3):
    """True where two backbone atoms lie within ``max_sep`` bonds of each other.

    Through-bond separation is derived from the known chain
    N(4k)-CA(4k+1)-C(4k+2)-N(4k+4), with O(4k+3) pendant on C. Excluding by atom-index
    difference instead would leave 1-4 pairs across the peptide bond in; they sit at
    ~3 A, overlap by more than 0.4 A, and would be counted as clashes in every structure.
    """
    key = (n_backbone, max_sep)
    if key in _BONDED_CACHE:
        return _BONDED_CACHE[key]
    n_res = n_backbone // 4
    adj = [[] for _ in range(n_backbone)]

    def link(a, b):
        adj[a].append(b)
        adj[b].append(a)

    for k in range(n_res):
        n_i, ca_i, c_i, o_i = 4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3
        link(n_i, ca_i)
        link(ca_i, c_i)
        link(c_i, o_i)
        if 4 * k + 4 < n_backbone:
            link(c_i, 4 * k + 4)

    mask = np.zeros((n_backbone, n_backbone), dtype=bool)
    for s in range(n_backbone):
        seen, frontier = {s: 0}, [s]
        for _ in range(max_sep):
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in seen:
                        seen[v] = seen[u] + 1
                        nxt.append(v)
            frontier = nxt
        mask[s, list(seen)] = True
    _BONDED_CACHE[key] = mask
    return mask


def _interleaved_backbone(coords, indices):
    """``[B, 4R, 3]`` with atoms ordered N, CA, C, O per residue."""
    N, CA, C, O = backbone_view(coords, indices)
    return torch.stack([N, CA, C, O], dim=2).reshape(N.shape[0], -1, 3)


def clash_score(coords, indices, exclude_sep=3):
    """Van der Waals overlaps of at least :data:`CLASH_OVERLAP`, per 1000 atoms.

    MolProbity-style but not MolProbity: backbone atoms only and no hydrogens, so the
    absolute value is not comparable to published clashscores, only across ensembles
    scored the same way. Scoring reference MD frames gives the baseline to compare against.

    :param coords: ``[B, n_atoms, 3]`` in Angstrom.
    :returns: ``clashscore`` and ``clashscore_std`` (clashes per 1000 backbone atoms, mean
        and standard deviation over structures), ``clashes_per_structure`` (count)
    """
    from scipy.spatial import cKDTree

    x = _interleaved_backbone(coords, indices).detach().cpu().numpy()
    n_frames, n_atoms, _ = x.shape
    radii = np.tile(_backbone_radii(), n_atoms // 4)
    cutoff = radii.max() * 2 - CLASH_OVERLAP
    bonded = bonded_mask(n_atoms, exclude_sep)

    per_frame = []
    for b in range(n_frames):
        pairs = cKDTree(x[b]).query_pairs(cutoff, output_type="ndarray")
        if len(pairs) == 0:
            per_frame.append(0)
            continue
        i, j = pairs[:, 0], pairs[:, 1]
        keep = ~bonded[i, j]
        i, j = i[keep], j[keep]
        d = np.linalg.norm(x[b, i] - x[b, j], axis=1)
        per_frame.append(int(np.sum((radii[i] + radii[j] - d) >= CLASH_OVERLAP)))

    per_frame = np.asarray(per_frame, float)
    return {
        "clashscore": float(1000 * per_frame.mean() / n_atoms),
        "clashscore_std": float(1000 * per_frame.std() / n_atoms),
        "clashes_per_structure": float(per_frame.mean()),
    }


def chain_breaks(coords, indices, threshold=CA_BREAK):
    """Consecutive CA-CA distances and the fraction exceeding ``threshold``.

    :param coords: ``[B, n_atoms, 3]`` in Angstrom; ``threshold`` in Angstrom.
    :returns: ``ca_ca_mean``, ``ca_ca_std`` and ``worst`` (Angstrom), ``frac_broken``
        (fraction of CA-CA pairs)
    """
    _, ca, _, _ = backbone_view(coords, indices)
    d = (ca[:, 1:] - ca[:, :-1]).norm(dim=-1).flatten()
    return {
        "ca_ca_mean": float(d.mean()),
        "ca_ca_std": float(d.std()),
        "frac_broken": float((d > threshold).float().mean()),
        "worst": float(d.max()),
    }


def non_planar_peptides(coords, indices, threshold=OMEGA_NONPLANAR):
    """Deviation of ``|omega|`` from 180 deg, and the fraction beyond ``threshold``.

    :param coords: ``[B, n_atoms, 3]`` in Angstrom; ``threshold`` in degrees.
    :returns: ``mean_abs_dev_from_180`` (degrees), ``frac_nonplanar`` (fraction of
        peptide bonds)
    """
    _, _, omega = torsions(coords, indices)
    dev = (torch.rad2deg(omega).abs() - 180.0).abs()
    return {
        "mean_abs_dev_from_180": float(dev.mean()),
        "frac_nonplanar": float((dev > threshold).float().mean()),
    }


def geometry_summary(coords, indices):
    """All three metrics, flattened into one dict."""
    check_indices(indices)
    x = as_tensor(coords)
    out = {f"clash_{k}": v for k, v in clash_score(x, indices).items()}
    out.update({f"ca_{k}": v for k, v in chain_breaks(x, indices).items()})
    out.update({f"omega_{k}": v for k, v in non_planar_peptides(x, indices).items()})
    return out

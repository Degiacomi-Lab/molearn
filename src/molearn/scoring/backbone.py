"""Backbone helpers for the geometry scores.

Coordinates are ``[B, n_atoms, 3]`` in Angstrom with an arbitrary atom selection. Atoms
are located through the per-residue index arrays built by
:meth:`PDBData._compute_backbone_indices` and exposed as ``PDBData.indices`` /
``MolearnAnalysis.indices``, so the selection only has to *contain* N, CA, C and O.
"""
import numpy as np
import torch

BACKBONE = ("N", "CA", "C", "O")
_EPS = 1e-8


def check_indices(indices):
    """Raise unless ``indices`` provides a complete N, CA, C, O set."""
    missing = [n for n in BACKBONE if n not in indices]
    if missing:
        raise ValueError(f"indices is missing backbone atoms {missing}")
    for n in BACKBONE:
        if np.any(np.asarray(indices[n]) < 0):
            raise ValueError(f"some residues have no {n} atom in the selection")


def as_tensor(x):
    """Coordinates as a float32 tensor; an existing tensor is returned unchanged."""
    if torch.is_tensor(x):
        return x
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def backbone_view(coords, indices):
    """``[B, n_atoms, 3]`` -> ``(N, CA, C, O)``, each ``[B, n_residues, 3]``."""
    check_indices(indices)
    x = as_tensor(coords)
    return tuple(x[:, torch.as_tensor(np.asarray(indices[n]), dtype=torch.long)]
                 for n in BACKBONE)


def torsions(coords, indices):
    """Signed phi, psi, omega in radians, each ``[B, n_residues - 1]``.

    The signs carry the backbone's handedness: distances, bond lengths, bond angles and
    ``|omega|`` are all reflection-invariant.
    """
    N, CA, C, O = backbone_view(coords, indices)

    def tors(p0, p1, p2, p3):
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1n = b1 / (b1.norm(dim=-1, keepdim=True) + _EPS)
        v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
        w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
        return torch.atan2((torch.cross(b1n, v, dim=-1) * w).sum(-1), (v * w).sum(-1))

    return (
        tors(C[:, :-1], N[:, 1:], CA[:, 1:], C[:, 1:]),     # phi
        tors(N[:, :-1], CA[:, :-1], C[:, :-1], N[:, 1:]),   # psi
        tors(CA[:, :-1], C[:, :-1], N[:, 1:], CA[:, 1:]),   # omega
    )

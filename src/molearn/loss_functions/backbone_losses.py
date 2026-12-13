"""Differentiable backbone losses used to train :class:`molearn.models.DMAE`.

All functions take coordinates ``[B, 4 * n_res, 3]`` in Angstrom, with atoms ordered N,
CA, C, O within each residue. None of them needs the structures to be superposed.

* :func:`dm_loss` -- reconstruction of the CA distance matrix, with separate weights for
  pairs close in sequence and the rest.
* :func:`clash_loss` -- soft repulsion between atoms that are not close in sequence.
* :func:`spread_loss` -- reconstructions must differ from each other at least as much as
  the inputs they came from, which makes a decoder ignoring its latent costly.
* :func:`responsiveness` and :func:`saturation_loss` -- structural change per unit of
  latent movement, measured on data and imposed at latent vectors away from it.
"""
import torch
import torch.nn.functional as F

__all__ = ["backbone_view", "dm_from_ca", "make_band_mask", "dm_loss", "clash_loss",
           "spread_loss", "responsiveness", "saturation_loss", "backbone_torsions"]


def backbone_view(coords):
    """``[B, 4R, 3]`` -> N, CA, C, O, each ``[B, R, 3]``."""
    x = coords.view(coords.shape[0], -1, 4, 3)
    return x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3]


def dm_from_ca(coords):
    """CA-CA distance matrix, ``[B, 4R, 3]`` -> ``[B, R, R]``."""
    B = coords.shape[0]
    ca = coords.view(B, -1, 4, 3)[:, :, 1, :]
    return torch.cdist(ca, ca)


def make_band_mask(n, k, device):
    """``[n, n]`` boolean mask of the pairs at most ``k`` apart in sequence."""
    idx = torch.arange(n, device=device)
    return (idx[:, None] - idx[None, :]).abs() <= k


def dm_loss(pred, target, band_mask, local_weight=1.0, nonlocal_weight=1.0,
            huber_delta=None):
    """Distance-matrix loss averaged separately over local and non-local pairs.

    Local pairs are a small fraction of the matrix, so averaging over all pairs at once
    would let the non-local ones dominate by sheer number. Each group is averaged over
    its own entries first, and the two weights then set the actual balance.

    :param pred: ``[B, R, R]`` predicted distances.
    :param target: ``[B, R, R]`` target distances.
    :param band_mask: ``[R, R]`` boolean mask of the local pairs, see :func:`make_band_mask`.
    :param huber_delta: if given, Huber loss with this threshold (Angstrom) instead of the
        squared error.
    :returns: ``(loss, local_term, nonlocal_term)``, the last two detached.
    """
    if huber_delta is None:
        err = (pred - target).pow(2)
    else:
        err = F.huber_loss(pred, target, reduction='none', delta=huber_delta)
    loc = err[:, band_mask].mean()
    nonloc = err[:, ~band_mask].mean()
    return local_weight * loc + nonlocal_weight * nonloc, loc.detach(), nonloc.detach()


def clash_loss(coords, dm=None, sep_mask=None, min_dist=3.0, chain_sep=3):
    """Soft repulsion between atoms closer than ``min_dist`` (Angstrom).

    A squared hinge on distance: zero for every pair further apart than ``min_dist``, so
    it does not compete with the distance-matrix term, and with a bounded gradient, which
    matters early in training when many pairs collide.

    :param coords: ``[B, n_atoms, 3]``.
    :param dm: precomputed ``[B, n_atoms, n_atoms]`` distances, optional.
    :param sep_mask: ``[n_atoms, n_atoms]`` mask of the pairs to consider. Defaults to the
        pairs more than ``chain_sep`` apart in atom index.
    """
    n = coords.shape[1]
    if dm is None:
        dm = torch.cdist(coords, coords)
    if sep_mask is None:
        idx = torch.arange(n, device=coords.device)
        sep_mask = (idx[:, None] - idx[None, :]).abs() > chain_sep
    viol = F.relu(min_dist - dm) * sep_mask
    return viol.pow(2).sum() / (coords.shape[0] * n)


def _pair_shift(n, device):
    """Index pairing each batch element with another one, for any batch size."""
    return (torch.arange(n, device=device) + max(1, n // 2)) % n


def _pair_spread(dm, j):
    """Mean absolute distance-matrix difference between each element and its partner."""
    return (dm - dm[j]).abs().mean(dim=(1, 2))


def spread_loss(dm_pred, dm_target):
    """Reconstructions must be no more alike than the inputs they came from.

    Batch elements are paired, and the loss is a hinge on the difference between the
    pair's mean absolute distance-matrix difference in the input and in the
    reconstruction. It is zero once reconstructions differ at least as much as the
    inputs, so it never pushes the model to exaggerate differences. A decoder emitting
    one structure for every input pays the full spread of the data.

    :param dm_pred: ``[B, R, R]`` distances of the reconstructions.
    :param dm_target: ``[B, R, R]`` distances of the inputs.
    """
    j = _pair_shift(dm_pred.shape[0], dm_pred.device)
    return F.relu(_pair_spread(dm_target, j) - _pair_spread(dm_pred, j)).mean()


def responsiveness(dm, z, min_dz=0.1):
    """Structural change per unit of latent movement, in Angstrom.

    The median over paired batch elements of ``|D_i - D_j| / |z_i - z_j|``. The median,
    and the floor ``min_dz`` on the denominator, keep pairs with nearly coincident latent
    vectors from dominating.

    :param dm: ``[B, R, R]`` distance matrices.
    :param z: ``[B, latent_dim]`` latent vectors of the same structures.
    """
    j = _pair_shift(dm.shape[0], dm.device)
    return (_pair_spread(dm, j) / (z - z[j]).norm(dim=-1).clamp(min=min_dz)).median()


def saturation_loss(dm, z, target_rate, min_dz=0.1):
    """Hinge penalising a decoder whose output changes too little as the latent moves.

    Intended for latent vectors away from the data, where there is no target to
    reconstruct. ``target_rate`` is typically a fraction of :func:`responsiveness` measured
    on the training batch, so the decoder is asked to keep changing outside the data at a
    rate comparable to the one inside it. The loss is zero once that rate is reached.

    On its own this term can be satisfied by distorted structures; use it together with
    terms that keep the decoded backbone physical at the same latent vectors (template
    FAPE, Ramachandran prior and clash), so that the change can only come from the
    backbone torsions.

    :param dm: ``[B, R, R]`` distances of the structures decoded from ``z``.
    :param z: ``[B, latent_dim]`` latent vectors.
    :param target_rate: required Angstrom of change per unit latent distance.
    """
    j = _pair_shift(dm.shape[0], dm.device)
    ratio = _pair_spread(dm, j) / (z - z[j]).norm(dim=-1).clamp(min=min_dz)
    return F.relu(target_rate - ratio).mean()


def backbone_torsions(coords):
    """Backbone torsions, in radians, each ``[B, R - 1]``.

    Returns ``(phi, psi, omega)`` where ``phi[k]`` is the phi of residue ``k + 1``,
    ``psi[k]`` the psi of residue ``k`` and ``omega[k]`` the peptide bond between residues
    ``k`` and ``k + 1``. Note the offset of one residue between ``phi`` and ``psi``; see
    :func:`molearn.loss_functions.rama_prior.phi_psi_pairs` for per-residue pairs.
    """
    N, CA, C, O = backbone_view(coords)

    def tors(p0, p1, p2, p3):
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1n = b1 / (b1.norm(dim=-1, keepdim=True) + 1e-8)
        v = b0 - (b0 * b1n).sum(-1, keepdim=True) * b1n
        w = b2 - (b2 * b1n).sum(-1, keepdim=True) * b1n
        return torch.atan2((torch.cross(b1n, v, dim=-1) * w).sum(-1), (v * w).sum(-1))

    return (tors(C[:, :-1], N[:, 1:], CA[:, 1:], C[:, 1:]),      # phi
            tors(N[:, :-1], CA[:, :-1], C[:, :-1], N[:, 1:]),    # psi
            tors(CA[:, :-1], C[:, :-1], N[:, 1:], CA[:, 1:]))    # omega

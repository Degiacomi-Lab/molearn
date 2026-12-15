"""Frame-scoped FAPE: a loss on the rigid backbone geometry that cannot see phi and psi.

FAPE (frame aligned point error) expresses atoms in the local frame of a residue and
compares them with the same atoms of a reference. Here each frame only sees a small
*scope* of atoms, chosen so that the loss covers bond lengths, bond angles and omega but
not the backbone torsions phi and psi:

* residue frame, from (N_i, CA_i, C_i), scope {N_i, CA_i, C_i}: the N-CA and CA-C bonds
  and the N-CA-C angle;
* peptide frame, from (CA_i, C_i, N_i+1), scope {CA_i, C_i, O_i, N_i+1, CA_i+1}: the C=O,
  C-N and N-CA bonds, the CA-C-O, CA-C-N and C-N-CA angles, and omega.

psi_i (N_i-CA_i-C_i-N_i+1) needs N_i and phi_i+1 (C_i-N_i+1-CA_i+1-C_i+1) needs C_i+1,
neither of which is in the peptide scope, so phi and psi are free while the rest of the
backbone is held rigid. The optional ``'residue+cterm'`` kind adds a frame on the last
residue's (CA, C, O), whose carbonyl no peptide frame reaches.

A nearly planar peptide unit is nearly achiral, so this loss is almost invariant to
reflection and does not fix the handedness of a structure. Use it together with
:mod:`molearn.loss_functions.rama_prior`, which does.

Coordinates are ``[B, 4 * n_res, 3]`` in Angstrom, atoms ordered N, CA, C, O per residue.
"""
import torch

from .backbone_losses import backbone_view

__all__ = ["KINDS", "local_frame", "local_coords", "build_template", "scoped_fape"]

EPS = 1e-8
#: frame kinds used by default
KINDS = ('residue', 'peptide')


def local_frame(a, b, c):
    """Right-handed orthonormal frame from three atoms, with its origin at ``b``.

    :param a, b, c: ``[..., 3]``.
    :returns: rotation ``[..., 3, 3]`` whose columns are the axes, and the origin ``[..., 3]``.
    """
    e1 = c - b
    e1 = e1 / (e1.norm(dim=-1, keepdim=True) + EPS)
    e3 = torch.cross(b - a, e1, dim=-1)
    e3 = e3 / (e3.norm(dim=-1, keepdim=True) + EPS)
    e2 = torch.cross(e3, e1, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1), b


def _frame_and_scope(coords, kind):
    """Atoms ``(a, b, c)`` defining each frame, and the ``[B, K, S, 3]`` atoms it sees."""
    N, CA, C, O = backbone_view(coords)
    if kind == 'residue':
        a, b, c = N, CA, C
        scope = torch.stack([N, CA, C], dim=2)                      # [B, R, 3, 3]
    elif kind == 'residue+cterm':
        a = torch.cat([N, CA[:, -1:]], dim=1)
        b = torch.cat([CA, C[:, -1:]], dim=1)
        c = torch.cat([C, O[:, -1:]], dim=1)
        scope = torch.cat([torch.stack([N, CA, C], dim=2),
                           torch.stack([CA[:, -1:], C[:, -1:], O[:, -1:]], dim=2)],
                          dim=1)                                    # [B, R+1, 3, 3]
    elif kind == 'peptide':
        a, b, c = CA[:, :-1], C[:, :-1], N[:, 1:]
        scope = torch.stack([CA[:, :-1], C[:, :-1], O[:, :-1],
                             N[:, 1:], CA[:, 1:]], dim=2)           # [B, R-1, 5, 3]
    else:
        raise ValueError(f"kind must be 'residue', 'residue+cterm' or 'peptide', "
                         f"got {kind!r}")
    return a, b, c, scope


def local_coords(coords, kind):
    """Scope atoms in their own frame, ``[B, 4R, 3]`` -> ``[B, K, S, 3]``.

    Invariant to rotation and translation of ``coords``.
    """
    a, b, c, scope = _frame_and_scope(coords, kind)
    R, origin = local_frame(a, b, c)
    rel = scope - origin.unsqueeze(2)
    return torch.einsum('bkij,bksj->bksi', R.transpose(-1, -2), rel)


def build_template(coords, kinds=KINDS):
    """Mean and standard deviation of the local coordinates over a dataset.

    The template is the reference for :func:`scoped_fape` where no target structure
    exists. Build it from the training data only.

    :param coords: ``[N, 4R, 3]`` structures.
    :returns: ``{kind: {'mean': [K, S, 3], 'std': [K, S, 3]}}``.
    """
    out = {}
    for kind in kinds:
        lc = local_coords(coords, kind)
        out[kind] = {'mean': lc.mean(0), 'std': lc.std(0)}
    return out


def scoped_fape(pred, target=None, template=None, kinds=KINDS, clamp=None,
                normalise=True, eps=1e-2):
    """Frame-scoped FAPE against a target structure or a template.

    Give exactly one of ``target`` and ``template``:

    * ``target`` ``[B, 4R, 3]``: compare each frame's scope with the same frame of the
      target, as in reconstruction;
    * ``template``: a dict from :func:`build_template`, compared with the mean local
      geometry, as at latent vectors that have no target.

    :param clamp: upper bound on each atom's error, in Angstrom.
    :param normalise: in template mode, divide each atom's error by the norm of its
        template standard deviation, so every coordinate is penalised relative to its own
        natural spread.
    :param eps: floor added to that norm, for coordinates constant by construction.
    :returns: ``(loss, parts)``, with ``parts`` holding the detached ``fape_residue`` and
        ``fape_peptide`` terms.
    """
    if (target is None) == (template is None):
        raise ValueError('give exactly one of target= or template=')

    total, parts = 0.0, {}
    for kind in kinds:
        p = local_coords(pred, kind)
        if target is not None:
            ref = local_coords(target, kind)
            d = (p - ref).norm(dim=-1)
        else:
            t = template[kind]
            d = (p - t['mean']).norm(dim=-1)
            if normalise:
                d = d / (t['std'].norm(dim=-1) + eps)
        if clamp is not None:
            d = d.clamp(max=clamp)
        e = d.mean()
        # 'residue+cterm' is reported as 'fape_residue'
        parts[f"fape_{kind.split('+')[0]}"] = e.detach()
        total = total + e
    return total, parts

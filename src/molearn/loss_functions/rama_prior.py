"""Ramachandran prior: a pooled (phi, psi) density used as a loss.

One density over (phi, psi) is built from every residue of every training structure. The
loss penalises torsion pairs that fall where this density is lower than in nearly all of
the training data, and is zero elsewhere, so a residue can move freely between populated
regions, which is what a conformational change does.

In a backbone-only representation a structure and its mirror image have the same
distances, bond lengths and bond angles; only the signs of phi and psi tell them apart.
Reflection maps (phi, psi) to (-phi, -psi), sending the populated right-handed helix
region to a nearly empty one, so this prior is what fixes the handedness of decoded
structures.

Both angles are periodic: binning, smoothing and interpolation all wrap at +/-180 deg.
Coordinates are ``[B, 4 * n_res, 3]`` in Angstrom, atoms ordered N, CA, C, O per residue.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .backbone_losses import backbone_torsions

__all__ = ["phi_psi_pairs", "build_density", "lookup", "rama_loss", "save", "load"]

PI = torch.pi


def phi_psi_pairs(coords):
    """Per-residue (phi, psi) in radians, ``[B, 4R, 3]`` -> ``[B, R - 2, 2]``.

    Element ``k`` holds residue ``k + 1``'s own phi and psi. The first and last residues,
    which lack phi and psi respectively, are dropped.
    """
    phi, psi, _ = backbone_torsions(coords)
    return torch.stack([phi[:, :-1], psi[:, 1:]], dim=-1)


def build_density(coords, nbins=72, smooth_bins=1.5, chunk=512):
    """Pooled log-density over (phi, psi) from a set of structures.

    A histogram on a periodic ``nbins`` x ``nbins`` grid is smoothed with a wrapped
    Gaussian (circular convolution by FFT), normalised and stored as a log-density.

    :param coords: ``[N, 4R, 3]`` structures, the training data only.
    :param int nbins: bins per angle.
    :param float smooth_bins: standard deviation of the smoothing Gaussian, in bins.
    :returns: dict with ``'logp'`` ``[nbins, nbins]``, ``'nbins'`` and ``'floor'``, the 1st
        percentile of the log-density at the training torsions. :func:`rama_loss` is zero
        above the floor.
    """
    edges = torch.linspace(-PI, PI, nbins + 1)
    hist = torch.zeros(nbins, nbins, dtype=torch.float64)
    for s in range(0, len(coords), chunk):
        p = phi_psi_pairs(torch.as_tensor(coords[s:s + chunk], dtype=torch.float32))
        p = p.reshape(-1, 2).double()
        i = torch.bucketize(p[:, 0].contiguous(), edges[1:-1].contiguous())
        j = torch.bucketize(p[:, 1].contiguous(), edges[1:-1].contiguous())
        hist.index_put_((i, j), torch.ones(len(p), dtype=torch.float64), accumulate=True)

    k = torch.arange(nbins, dtype=torch.float64)
    k = torch.minimum(k, nbins - k)                       # wrapped distance from bin 0
    g = torch.exp(-0.5 * (k / smooth_bins) ** 2)
    g = g / g.sum()
    ker = g[:, None] * g[None, :]
    dens = torch.fft.ifft2(torch.fft.fft2(hist) * torch.fft.fft2(ker)).real
    dens = dens.clamp_min(0)
    dens = dens / dens.sum()
    logp = torch.log(dens + 1e-12).float()

    grid = {'logp': logp, 'nbins': nbins}
    vals = []
    for s in range(0, len(coords), chunk):
        p = phi_psi_pairs(torch.as_tensor(coords[s:s + chunk], dtype=torch.float32))
        vals.append(lookup(p, grid).reshape(-1))
    grid['floor'] = _quantile(torch.cat(vals), 0.01)
    return grid


def _quantile(values, q):
    """Quantile ``q`` (between 0 and 1) of a 1-D tensor, with linear interpolation.

    Sorting has no limit on the number of values, unlike ``torch.quantile``, so this
    works for any size of training set.
    """
    ordered, _ = torch.sort(values.reshape(-1))
    position = q * (ordered.numel() - 1)
    lower = int(position)
    if lower + 1 < ordered.numel():
        upper = lower + 1
    else:
        upper = lower
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def lookup(pairs, grid):
    """Differentiable log-density at each (phi, psi), ``[B, K, 2]`` -> ``[B, K]``.

    Bilinear interpolation with ``grid_sample``. The map is tiled 3 x 3 first, so that
    interpolation across +/-180 deg uses the neighbouring bins on the other side.
    """
    logp = grid['logp'].to(pairs.device)
    n = logp.shape[-1]
    tiled = logp.repeat(3, 3)[None, None]                  # [1, 1, 3n, 3n]
    # u counts bins from the left edge of the tiled map: -180 deg is the left edge of the
    # centre tile (u = n), and the centre of bin i is at u = n + i + 0.5
    u = (pairs / (2 * PI) + 0.5) * n + n
    # with align_corners=False, grid_sample places -1 and +1 on the outer edges of the
    # map, which is 3n bins wide
    g = u / (1.5 * n) - 1.0
    # grid_sample indexes (x, y) = (last dim, second-to-last) = (psi, phi)
    samp = torch.stack([g[..., 1], g[..., 0]], dim=-1).unsqueeze(1)   # [B, 1, K, 2]
    out = F.grid_sample(tiled.expand(pairs.shape[0], -1, -1, -1), samp,
                        mode='bilinear', align_corners=False)
    return out[:, 0, 0, :]


def rama_loss(coords, grid, floor=None):
    """Mean of ``relu(floor - log p(phi, psi))`` over residues and structures.

    :param coords: ``[B, 4R, 3]``.
    :param grid: density from :func:`build_density`.
    :param floor: overrides ``grid['floor']``.
    """
    pairs = phi_psi_pairs(coords)
    logp = lookup(pairs, grid)
    f = grid['floor'] if floor is None else floor
    return F.relu(f - logp).mean()


def save(grid, path):
    """Save a density to ``path``, with its ``nbins`` and ``floor`` also in a ``.json``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(grid, path)
    meta = path.with_suffix('.json')
    meta.write_text(json.dumps({'nbins': grid['nbins'], 'floor': grid['floor']}, indent=1))
    return path


def load(path, device=None):
    """Load a density saved by :func:`save`."""
    return torch.load(path, map_location=device or 'cpu', weights_only=False)

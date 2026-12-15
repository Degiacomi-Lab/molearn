"""Length scales of the DMAE loss and encoder, measured from the training data.

Every constant of :func:`molearn.loss_functions.backbone_losses.dm_loss` and of the
encoder's radial basis is a length: how far apart the ends of the protein are, how many
residues count as local, and how large a distance error is treated as an outlier. They
differ from protein to protein, so :func:`measure` reads them off the training structures
instead of using fixed values.

The conformational signal of a residue pair is the standard deviation of its CA-CA
distance across frames. It needs no labels or predefined states, so the same measurement
applies however many conformational states the data contains.
"""
import torch

from .backbone_losses import dm_from_ca

__all__ = ["signal_profile", "measure", "report"]


def _subsample(coords, max_frames):
    if len(coords) <= max_frames:
        return coords
    idx = torch.linspace(0, len(coords) - 1, max_frames).long()
    return coords[idx]


def signal_profile(coords, max_frames=300):
    """Conformational signal as a function of sequence separation.

    :param coords: ``[N, 4R, 3]`` structures in Angstrom.
    :param max_frames: frames used, evenly spaced over ``coords``.
    :returns: ``(sep, sig)``, where ``sig[s]`` is the median, over residue pairs ``s``
        apart in sequence, of the standard deviation of their CA-CA distance.
    """
    D = dm_from_ca(_subsample(coords, max_frames))          # [F, R, R]
    sd = D.std(dim=0)                                        # [R, R]
    R = sd.shape[0]
    idx = torch.arange(R)
    sep = (idx[:, None] - idx[None, :]).abs()
    out = torch.zeros(R)
    for s in range(1, R):
        out[s] = sd[sep == s].median()
    return torch.arange(R), out


def measure(coords, max_frames=300, local_frac=0.25, min_band=4, max_band=8,
            margin=1.15):
    """Measure the length-scaled constants of the DMAE loss and encoder.

    :param coords: ``[N, 4R, 3]`` training structures in Angstrom.
    :param max_frames: frames used, evenly spaced over ``coords``.
    :param local_frac: a separation counts as local while its signal is below this
        fraction of the long-range signal.
    :param min_band, max_band: bounds on ``band_k``. The band is kept short because the
        frame-scoped FAPE already constrains pairs a few residues apart.
    :param margin: ``d_max`` is the largest CA-CA distance times this factor.
    :returns: dict with

        * ``d_max``: last radial basis centre of the encoder, in Angstrom;
        * ``band_k``: largest sequence separation treated as local;
        * ``w_dm_local``, ``w_dm_nonlocal``: weights of the local and non-local
          distance-matrix terms, in proportion to the signal each carries;
        * ``huber_delta_start``, ``huber_delta_end``: endpoints of the Huber threshold
          annealing, in Angstrom;
        * the raw measurements ``diameter``, ``sig_local``, ``sig_nonlocal``,
          ``plateau``, ``n_res`` and ``n_frames_used``.
    """
    X = _subsample(coords, max_frames)
    D = dm_from_ca(X)
    R = D.shape[-1]

    # the maximum, not a percentile: distances beyond d_max all look the same to the
    # encoder, so no distance in the data may exceed it
    diameter = float(D.max())
    d_max = diameter * margin

    sep_full, sig = signal_profile(coords, max_frames)

    plateau = float(sig[int(0.75 * R):].median())
    band_k = min_band
    for s in range(min_band, min(max_band, R)):
        if float(sig[s]) < local_frac * plateau:
            band_k = s
        else:
            break

    idx = torch.arange(R)
    sepm = (idx[:, None] - idx[None, :]).abs()
    band = sepm <= band_k
    sd = D.std(dim=0)
    sig_local = float(sd[band & (sepm > 0)].median())
    sig_nonlocal = float(sd[~band].median())
    w_local = min(1.0, max(0.02, sig_local / (sig_nonlocal + 1e-9)))

    # start below the bulk of the non-local spread, so early outliers stay bounded, and
    # end above nearly all of it, so the pairs carrying the signal get a quadratic loss
    nl = sd[~band]
    q = torch.quantile(nl, torch.tensor([0.5, 0.99]))
    huber_start = max(0.5, 2.0 * float(q[0]))
    huber_end = max(huber_start * 2, 2.0 * float(q[1]))

    return {
        'd_max': round(d_max, 1),
        'band_k': int(band_k),
        'w_dm_local': round(w_local, 3),
        'w_dm_nonlocal': 1.0,
        'huber_delta_start': round(huber_start, 2),
        'huber_delta_end': round(huber_end, 2),
        'diameter': round(diameter, 1),
        'sig_local': round(sig_local, 3),
        'sig_nonlocal': round(sig_nonlocal, 3),
        'plateau': round(plateau, 3),
        'n_res': int(R),
        'n_frames_used': int(len(X)),
    }


def report(m):
    """Summary of :func:`measure`'s output, one line per constant."""
    return '\n'.join([
        f"  protein            {m['n_res']} residues, {m['diameter']} A across"
        f"  ({m['n_frames_used']} frames sampled)",
        f"  d_max              {m['d_max']} A",
        f"  band_k             {m['band_k']}    "
        f"(local signal {m['sig_local']} A vs non-local {m['sig_nonlocal']} A)",
        f"  w_dm_local         {m['w_dm_local']}  vs non-local 1.0",
        f"  huber_delta        {m['huber_delta_start']} -> {m['huber_delta_end']} A",
    ])

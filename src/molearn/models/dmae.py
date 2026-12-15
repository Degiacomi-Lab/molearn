"""DMAE: distance-matrix autoencoder with an attention encoder and a residue-wise decoder.

The encoder reads the CA-CA distance matrix, so the latent vector is invariant to
rotation and translation of the input. Residues are tokens of a transformer whose only
per-residue input is a learned index embedding. Every pairwise distance is expanded in a
bank of Gaussian radial basis functions and enters each attention layer as a learned
per-head bias. Attention pooling and a small MLP map the residue features to the latent
vector.

The decoder maps the latent vector to a short feature sequence, upsamples it to one
feature vector per residue, refines it with residual 1-D convolutions and emits the four
backbone atoms of every residue from a shared per-residue head. The output is added to a
mean structure, so the network learns displacements from it.

The radial basis centres follow a power law, ``linspace(0, d_max**(1/p), n_rbf)**p``,
which places them densely at short range, where contact geometry is resolved, and
sparsely at long range, where only the separation of domains is. ``d_max`` must cover the
largest CA-CA distance of the protein: Gaussians centred well below a distance underflow
to zero, and every longer distance would then look identical to the encoder.
:func:`molearn.loss_functions.loss_scales.measure` reads it off the training data, and
:class:`molearn.trainers.DMAE_Trainer` sets it automatically.

Conventions:

* coordinates are ``[B, 4 * n_res, 3]`` in Angstrom, with atoms ordered N, CA, C, O
  within each residue (``PDBData(standardise=False)`` with ``atoms=['N', 'CA', 'C', 'O']``);
* the latent vector is ``[B, latent_dim]``; :meth:`DMAE.decode` also accepts
  ``[B, 1, latent_dim]`` and ``[B, latent_dim, 1]``;
* the residue embedding fixes ``n_res``, so a model is specific to one protein.
"""
import torch
from torch import nn

__all__ = ["DMAE", "RBF", "AttentionEncoder", "Decoder"]

#: values of the ``arch`` checkpoint key identifying this model
ARCH_NAMES = ("dmae", "dmae4")


class RBF(nn.Module):
    """Expand distances into a bank of Gaussians, ``[...] -> [..., n_rbf]``.

    Centres follow ``linspace(0, d_max**(1/p), n_rbf)**p``, crowding towards zero for
    ``p > 1``; ``p = 1`` gives uniform spacing. The width of each Gaussian is the spacing
    between its neighbouring centres, so the bank tiles the range without gaps.

    :param int n_rbf: number of Gaussians.
    :param float d_max: position of the last centre, in Angstrom.
    :param float spacing_power: exponent ``p`` of the centre spacing.
    """

    def __init__(self, n_rbf=32, d_max=40.0, spacing_power=1.5):
        super().__init__()
        self.d_max, self.spacing_power = float(d_max), float(spacing_power)
        u = torch.linspace(0.0, float(d_max) ** (1.0 / spacing_power), n_rbf)
        centres = u ** spacing_power
        # each Gaussian is as wide as the gap to its neighbours; the two ends reuse the
        # single gap they have, so no channel gets zero width
        gaps = centres[1:] - centres[:-1]
        widths = torch.cat([gaps[:1], (gaps[:-1] + gaps[1:]) / 2, gaps[-1:]])
        self.register_buffer('centres', centres)
        self.register_buffer('widths', widths.clamp(min=1e-3))

    def forward(self, d):
        z = (d.unsqueeze(-1) - self.centres) / self.widths
        return torch.exp(-z * z)


class DistanceBiasedAttention(nn.Module):
    """Multi-head self-attention over residues with a learned per-head distance bias."""

    def __init__(self, dim, heads=4, bias_hidden=32):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.h, self.dk = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.bias = nn.Sequential(nn.Linear(bias_hidden, bias_hidden), nn.SiLU(),
                                  nn.Linear(bias_hidden, heads))

    def forward(self, x, rbf):
        """``x``: ``[B, R, C]``; ``rbf``: ``[B, R, R, n_rbf]`` -> ``[B, R, C]``."""
        B, R, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, R, self.h, self.dk).transpose(1, 2)        # [B, h, R, dk]
        k = k.view(B, R, self.h, self.dk).transpose(1, 2)
        v = v.view(B, R, self.h, self.dk).transpose(1, 2)
        b = self.bias(rbf).permute(0, 3, 1, 2)                   # [B, h, R, R]
        a = (q @ k.transpose(-1, -2)) / self.dk ** 0.5 + b
        x = (a.softmax(-1) @ v).transpose(1, 2).reshape(B, R, C)
        return self.out(x)


class Block(nn.Module):
    """Pre-norm transformer block: distance-biased attention, then a feed-forward layer."""

    def __init__(self, dim, heads, bias_hidden, mlp_mult=2):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = DistanceBiasedAttention(dim, heads, bias_hidden)
        self.ff = nn.Sequential(nn.Linear(dim, mlp_mult * dim), nn.SiLU(),
                                nn.Linear(mlp_mult * dim, dim))

    def forward(self, x, rbf):
        x = x + self.attn(self.n1(x), rbf)
        return x + self.ff(self.n2(x))


class AttentionPool2d(nn.Module):
    """Learned soft-attention pooling over the positions of a feature map."""

    def __init__(self, channels):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, x):
        """``[B, C, H, W]`` -> ``[B, C]``."""
        B, C, H, W = x.shape
        a = self.score(x).view(B, 1, H * W).softmax(-1)
        return (x.view(B, C, H * W) * a).sum(-1)


class AttentionEncoder(nn.Module):
    """CA distance matrix ``[B, 1, R, R]`` -> latent vector ``[B, latent_dim]``."""

    def __init__(self, n_res, latent_dim, dim=128, heads=4, n_layers=4, n_rbf=32,
                 d_max=40.0, spacing_power=1.5):
        super().__init__()
        self.rbf = RBF(n_rbf, d_max, spacing_power)
        # geometry enters only through the distance bias; the per-residue input is a
        # learned index embedding, which keeps the encoder invariant to rigid motion
        self.embed = nn.Embedding(n_res, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, n_rbf) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentionPool2d(dim)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(),
                                  nn.Linear(dim, latent_dim))
        self.n_res = n_res

    def forward(self, dm):
        d = dm.squeeze(1)
        B, R, _ = d.shape
        rbf = self.rbf(d)
        x = self.embed(torch.arange(R, device=d.device)).expand(B, -1, -1)
        for blk in self.blocks:
            x = blk(x, rbf)
        x = self.norm(x)
        return self.head(self.pool(x.transpose(1, 2).unsqueeze(-1)))


class ResBlock1d(nn.Module):
    """Residual block of two 1-D convolutions with group normalisation."""

    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=1), nn.GroupNorm(min(8, ch), ch),
            nn.SiLU(),
            nn.Conv1d(ch, ch, 3, padding=1), nn.GroupNorm(min(8, ch), ch),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))


class Decoder(nn.Module):
    """Latent vector ``[B, latent_dim]`` -> backbone coordinates ``[B, 4 * n_res, 3]``.

    A linear layer produces ``seed_len`` feature vectors, which are upsampled by factors
    of two to ``n_res`` and refined by ``n_blocks`` residual blocks. A shared 1x1
    convolution then emits the four backbone atoms of each residue from its feature
    vector. The sequence can only be upsampled, so for a protein shorter than
    ``seed_len`` the initial sequence has ``n_res`` vectors.
    """

    def __init__(self, n_res, latent_dim, width=256, n_blocks=6, seed_len=28):
        super().__init__()
        if seed_len > n_res:
            seed_len = n_res
        self.n_res, self.seed_len, self.width = n_res, seed_len, width
        self.from_latent = nn.Linear(latent_dim, width * seed_len)

        ups, cur = [], seed_len
        while cur < n_res:
            nxt = min(cur * 2, n_res)
            ups.append(nn.Sequential(
                nn.Upsample(size=nxt, mode='linear', align_corners=False),
                nn.Conv1d(width, width, 3, padding=1),
                nn.GroupNorm(min(8, width), width),
                nn.SiLU(),
            ))
            cur = nxt
        self.ups = nn.ModuleList(ups)
        self.trunk = nn.Sequential(*[ResBlock1d(width) for _ in range(n_blocks)])
        self.head = nn.Conv1d(width, 12, 1)

    def forward(self, z):
        B = z.shape[0]
        h = self.from_latent(z).view(B, self.width, self.seed_len)
        for u in self.ups:
            h = u(h)
        h = self.trunk(h)
        out = self.head(h)                       # [B, 12, R]
        return out.permute(0, 2, 1).reshape(B, self.n_res * 4, 3)


class DMAE(nn.Module):
    """Distance-matrix autoencoder: attention encoder and residue-wise decoder.

    :param int n_res: number of residues.
    :param int latent_dim: size of the latent vector.
    :param int dim: width of the encoder's residue features.
    :param int heads: attention heads per encoder layer.
    :param int n_layers: number of encoder layers.
    :param int n_rbf: number of radial basis functions.
    :param float d_max: last radial basis centre, in Angstrom. It must cover the largest
        CA-CA distance of the protein; see the module documentation.
    :param float spacing_power: exponent of the radial basis centre spacing.
    :param int width: channel width of the decoder.
    :param int n_blocks: residual blocks in the decoder.
    :param int seed_len: length of the decoder's initial feature sequence, reduced to
        ``n_res`` for a protein shorter than this.
    :param mean_structure: ``[4 * n_res, 3]`` structure, in Angstrom, added to the decoder
        output. Zeros if omitted; it is stored as a buffer, so a checkpoint restores it.
    """

    def __init__(self, n_res, latent_dim=2, dim=128, heads=4, n_layers=4, n_rbf=32,
                 d_max=None, spacing_power=1.5, width=256, n_blocks=6, seed_len=28,
                 mean_structure=None):
        super().__init__()
        if d_max is None:
            raise ValueError(
                "d_max must be given; measure it from the training data with "
                "molearn.loss_functions.loss_scales.measure, or let DMAE_Trainer set it")
        self.n_res = n_res
        self.latent_dim = latent_dim
        self.encoder = AttentionEncoder(n_res, latent_dim, dim, heads, n_layers,
                                        n_rbf, d_max, spacing_power)
        self.decoder = Decoder(n_res, latent_dim, width, n_blocks, seed_len)
        if mean_structure is None:
            mean_structure = torch.zeros(n_res * 4, 3)
        self.register_buffer('mean_structure', torch.as_tensor(
            mean_structure, dtype=torch.float32).reshape(n_res * 4, 3).clone())

    @staticmethod
    def coords_to_ca_dm(coords):
        """``[B, 4 * n_res, 3]`` -> CA-CA distance matrix ``[B, 1, n_res, n_res]``."""
        B = coords.shape[0]
        ca = coords.view(B, -1, 4, 3)[:, :, 1, :]
        return torch.cdist(ca, ca).unsqueeze(1)

    def encode(self, coords):
        """``[B, 4 * n_res, 3]`` coordinates in Angstrom -> ``[B, latent_dim]``."""
        if coords.dim() != 3 or coords.shape[1] != 4 * self.n_res or coords.shape[2] != 3:
            raise ValueError(
                f"expected coordinates of shape [B, {4 * self.n_res}, 3] (N, CA, C, O of "
                f"{self.n_res} residues), got {list(coords.shape)}")
        return self.encoder(self.coords_to_ca_dm(coords))

    def decode(self, z):
        """``[B, latent_dim]`` -> ``[B, 4 * n_res, 3]`` coordinates in Angstrom.

        ``[B, 1, latent_dim]`` and ``[B, latent_dim, 1]`` are accepted too.
        """
        return self.decoder(z.reshape(z.shape[0], -1)) + self.mean_structure

    def forward(self, coords):
        return self.decode(self.encode(coords))

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """Rebuild a model saved by :class:`molearn.trainers.DMAE_Trainer`.

        The checkpoint must carry ``arch`` set to ``'dmae'`` (or ``'dmae4'``, the name
        used before this model was added to molearn) and the constructor arguments under
        ``network_kwargs``. The model is returned in eval mode.

        :param path: checkpoint file.
        :param device: device to place the model on.
        """
        ck = torch.load(path, map_location="cpu", weights_only=False)
        arch = ck.get("arch")
        if arch not in ARCH_NAMES:
            raise ValueError(f"{path} has arch={arch!r}, not a DMAE checkpoint")
        kwargs = {k: v for k, v in ck["network_kwargs"].items() if k != "mean_structure"}
        model = cls(**kwargs)
        model.load_state_dict(ck["model_state_dict"])
        return model.to(device).eval()

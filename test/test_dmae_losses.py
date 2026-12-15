"""Properties of the DMAE backbone losses: FAPE, the Ramachandran prior and the loss scales.

1. pairing       phi/psi pairs match independently computed dihedrals
2. islands       the pooled density favours alpha_R and beta over their forbidden regions
3. mirror        reflection: distance matrix and FAPE nearly blind, Ramachandran not
4. phi/psi free  FAPE ignores a rotation about the N-CA or CA-C bond
5. rigidity      FAPE responds to bond and angle perturbation
6. scales        measured d_max covers the largest CA-CA distance
"""
import os
import sys
import unittest
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from molearn.data import PDBData  # noqa: E402
from molearn.loss_functions import fape, loss_scales, rama_prior  # noqa: E402
from molearn.loss_functions.backbone_losses import (backbone_torsions, dm_from_ca,  # noqa: E402
                                                    spread_loss)

HERE = os.path.dirname(os.path.abspath(__file__))


def load_frames():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = PDBData(filename=os.path.join(HERE, "MurD_test.dcd"),
                    topology=os.path.join(HERE, "MurD_test_topo.pdb"),
                    atoms=["N", "CA", "C", "O"], fix_terminal=True, standardise=False)
        d.prepare_dataset()
    return torch.as_tensor(np.asarray(d.dataset), dtype=torch.float32)


def dihedral_np(p0, p1, p2, p3):
    """Signed dihedral in degrees, independent of the library implementation."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return np.degrees(np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w)))


def rotate_downstream(x, start, axis_a, axis_b, angle):
    """Rotate atoms ``start:`` of ``x`` [n_atoms, 3] about the axis through atoms
    ``axis_a`` and ``axis_b`` by ``angle`` radians (Rodrigues' formula)."""
    x = x.clone()
    origin = x[axis_b]
    k = x[axis_b] - x[axis_a]
    k = k / k.norm()
    p = x[start:] - origin
    c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
    p = p * c + torch.cross(k.expand_as(p), p, dim=-1) * s + \
        k * (p @ k)[:, None] * (1 - c)
    x[start:] = p + origin
    return x


class TestDMAELosses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = load_frames()
        cls.tmpl = fape.build_template(cls.X)
        cls.grid = rama_prior.build_density(cls.X)

    def test_phi_psi_pairing(self):
        x = self.X[:1]
        pairs = np.degrees(rama_prior.phi_psi_pairs(x)[0].numpy())
        c = x.view(1, -1, 4, 3)[0].numpy()
        N, CA, C = c[:, 0], c[:, 1], c[:, 2]
        for r in (1, 5, 100, 200):
            phi = dihedral_np(C[r - 1], N[r], CA[r], C[r])
            psi = dihedral_np(N[r], CA[r], C[r], N[r + 1])
            self.assertLess(abs(((pairs[r - 1, 0] - phi + 180) % 360) - 180), 1e-3)
            self.assertLess(abs(((pairs[r - 1, 1] - psi + 180) % 360) - 180), 1e-3)

    def test_density_islands(self):
        def lp(phi_deg, psi_deg):
            p = torch.deg2rad(torch.tensor([[[phi_deg, psi_deg]]], dtype=torch.float32))
            return float(rama_prior.lookup(p, self.grid)[0, 0])
        self.assertGreater(lp(-63, -43), lp(63, 43) + 2.0, "alpha_R not favoured over its mirror")
        self.assertGreater(lp(-120, 130), lp(0, -120) + 2.0, "beta not favoured over a forbidden region")

    def test_lookup_returns_bin_value_at_bin_centre(self):
        n = 72
        logp = torch.zeros(n, n)
        logp[20, 50] = 1.0
        logp[0, n - 1] = 2.0                      # a bin next to the periodic boundary
        grid = {"logp": logp, "nbins": n}
        width = 2 * torch.pi / n
        for (i, j), expected in (((20, 50), 1.0), ((0, n - 1), 2.0)):
            phi = -torch.pi + (i + 0.5) * width
            psi = -torch.pi + (j + 0.5) * width
            value = rama_prior.lookup(torch.tensor([[[phi, psi]]]), grid)
            self.assertAlmostEqual(float(value), expected, places=4)

    def test_quantile_matches_torch(self):
        values = torch.randn(1001, generator=torch.Generator().manual_seed(0))
        for q in (0.0, 0.01, 0.5, 1.0):
            self.assertAlmostEqual(rama_prior._quantile(values, q),
                                   float(torch.quantile(values, q)), places=5)

    def test_mirror(self):
        x = self.X[:8]
        m = x * torch.tensor([-1.0, 1.0, 1.0])
        self.assertLess(float((dm_from_ca(x) - dm_from_ca(m)).abs().max()), 1e-3)
        f_x, _ = fape.scoped_fape(x, template=self.tmpl)
        f_m, _ = fape.scoped_fape(m, template=self.tmpl)
        r_x = rama_prior.rama_loss(x, self.grid)
        r_m = rama_prior.rama_loss(m, self.grid)
        d_fape = abs(float(f_m) - float(f_x)) / float(f_x)
        d_rama = (float(r_m) - float(r_x)) / max(float(r_x), 1e-6)
        self.assertLess(d_fape, 0.25, "frame FAPE should be nearly reflection-blind")
        self.assertGreater(d_rama, 20 * d_fape, "the Ramachandran prior must dominate handedness")

    def test_phi_psi_free(self):
        x = self.X[0]
        r = 200
        # psi_r: rotate O_r and everything after it about CA_r-C_r
        y = rotate_downstream(x, 4 * r + 3, 4 * r + 1, 4 * r + 2, 0.7)
        # phi_r: rotate C_r and everything after it about N_r-CA_r
        y = rotate_downstream(y, 4 * r + 2, 4 * r, 4 * r + 1, -0.6)
        phi0, psi0, om0 = backbone_torsions(x[None])
        phi1, psi1, om1 = backbone_torsions(y[None])
        changed = ((phi1 - phi0).abs() > 1e-3) | ((psi1 - psi0).abs() > 1e-3)
        self.assertEqual(int(changed.sum()), 2, "exactly phi_r and psi_r should change")
        self.assertLess(float((om1 - om0).abs().max()), 1e-4)
        self.assertGreater(float((x - y).norm(dim=-1).max()), 1.0, "test is vacuous if nothing moved")
        f, _ = fape.scoped_fape(y[None], target=x[None])
        self.assertLess(float(f), 1e-3, "FAPE must be blind to phi and psi")

    def test_rigidity(self):
        x = self.X[:4].clone()
        base, _ = fape.scoped_fape(x, template=self.tmpl)
        stretched = x.clone().view(4, -1, 4, 3)
        stretched[:, :, 2] += 0.10 * torch.nn.functional.normalize(
            stretched[:, :, 2] - stretched[:, :, 1], dim=-1)
        f_bond, _ = fape.scoped_fape(stretched.view(4, -1, 3), template=self.tmpl)
        torch.manual_seed(0)
        bent = x.clone().view(4, -1, 4, 3)
        bent[:, :, 0] += 0.15 * torch.randn_like(bent[:, :, 0])
        f_ang, _ = fape.scoped_fape(bent.view(4, -1, 3), template=self.tmpl)
        self.assertGreater(float(f_bond), 1.5 * float(base))
        self.assertGreater(float(f_ang), 1.5 * float(base))

    def test_spread_zero_for_identical_and_positive_for_collapse(self):
        d = dm_from_ca(self.X[:6])
        self.assertEqual(float(spread_loss(d, d)), 0.0)
        collapsed = d[:1].expand_as(d)
        self.assertGreater(float(spread_loss(collapsed, d)), 0.0)

    def test_scales(self):
        m = loss_scales.measure(self.X)
        self.assertGreaterEqual(m["d_max"], float(dm_from_ca(self.X).max()))
        self.assertTrue(4 <= m["band_k"] <= 8)
        self.assertLess(m["huber_delta_start"], m["huber_delta_end"])


if __name__ == "__main__":
    unittest.main()

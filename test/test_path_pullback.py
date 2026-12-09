import unittest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(sys.path[0]), "src"))
from molearn.analysis.path import oversample, pullback_oversample, pullback_step_lengths, structure_step_lengths, get_path

import numpy as np
import torch


class NonlinearDecoderNet(torch.nn.Module):
    def __init__(self, latent_dim=2, n_atoms=8, hidden=16):
        super().__init__()
        self.n_atoms = n_atoms
        self.net = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, n_atoms * 3),
        )
        with torch.no_grad():
            self.net[0].weight.mul_(3.0)
            self.net[2].weight.mul_(2.0)

    def decode(self, z):
        return self.net(z).view(-1, self.n_atoms, 3)


class PaddedDecoderNet(torch.nn.Module):
    '''
    Decoder returning the atoms of a molecule, followed by extra atoms which
    do not belong to it (as foldingnet does).
    '''

    def __init__(self, molecule, n_padding=4):
        super().__init__()
        self.molecule = molecule
        self.padding = NonlinearDecoderNet(molecule.net[0].in_features, n_padding)

    def decode(self, z):
        return torch.cat([self.molecule.decode(z), 5.0 * self.padding.decode(z)], dim=1)


def _consecutive_drmsd_gaps(network, samples, n_atoms):
    with torch.no_grad():
        z = torch.as_tensor(samples, dtype=torch.float32)
        coords = network.decode(z)[:, :n_atoms, :]
    iu = torch.triu_indices(n_atoms, n_atoms, offset=1)
    dm = torch.norm(coords[:, iu[0]] - coords[:, iu[1]], dim=-1)
    diffs = dm[1:] - dm[:-1]
    return torch.sqrt((diffs ** 2).mean(dim=-1)).numpy()


class Test_PullbackOversample(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.n_atoms = 8
        self.latent_dim = 2
        self.network = NonlinearDecoderNet(self.latent_dim, self.n_atoms)
        self.pts = 10
        self.n_quad = 32

    def test_short_segment_matches_oversample(self):
        crd = np.array([[0.0, 0.0], [1e-3, 5e-4]])
        euclid = oversample(crd, pts=self.pts)
        pullback = pullback_oversample(crd, self.pts,
                                       network=self.network,
                                       n_atoms=self.n_atoms,
                                       n_quad=self.n_quad)
        self.assertEqual(euclid.shape, pullback.shape)
        self.assertTrue(np.allclose(euclid, pullback, atol=1e-5))

    def test_long_segment_diverges_from_oversample(self):
        crd = np.array([[-2.0, 1.0], [2.5, -1.5]])
        euclid = oversample(crd, pts=self.pts)
        pullback = pullback_oversample(crd, self.pts,
                                       network=self.network,
                                       n_atoms=self.n_atoms,
                                       n_quad=self.n_quad)
        self.assertEqual(euclid.shape, pullback.shape)
        self.assertFalse(np.allclose(euclid, pullback, atol=1e-2))

    def test_consecutive_decoded_gaps_more_uniform_than_euclidean(self):
        crd = np.array([[-2.0, 1.0], [2.5, -1.5]])
        euclid = oversample(crd, pts=self.pts)
        pullback = pullback_oversample(crd, self.pts,
                                       network=self.network,
                                       n_atoms=self.n_atoms,
                                       n_quad=self.n_quad)
        gaps_e = _consecutive_drmsd_gaps(self.network, euclid, self.n_atoms)
        gaps_p = _consecutive_drmsd_gaps(self.network, pullback, self.n_atoms)
        cv_euclid = gaps_e.std() / gaps_e.mean()
        cv_pullback = gaps_p.std() / gaps_p.mean()
        self.assertLess(cv_pullback, 0.15)
        self.assertGreater(cv_euclid, 0.30)

    def test_atoms_beyond_n_atoms_are_ignored(self):
        crd = np.array([[-2.0, 1.0], [2.5, -1.5]])
        padded = PaddedDecoderNet(self.network)
        reference = pullback_oversample(crd, self.pts,
                                        network=self.network,
                                        n_atoms=self.n_atoms,
                                        n_quad=self.n_quad)

        # the atoms of the molecule alone yield the same points as a decoder without extra atoms
        restricted = pullback_oversample(crd, self.pts,
                                         network=padded,
                                         n_atoms=self.n_atoms,
                                         n_quad=self.n_quad)
        self.assertTrue(np.allclose(reference, restricted, atol=1e-6))

        # without n_atoms, the extra atoms contribute and alter the points
        everything = pullback_oversample(crd, self.pts,
                                         network=padded,
                                         n_quad=self.n_quad)
        self.assertEqual(reference.shape, everything.shape)
        self.assertFalse(np.allclose(reference, everything, atol=1e-2))

    def test_network_in_training_mode(self):
        crd = np.array([[-2.0, 1.0], [2.5, -1.5]])
        reference = pullback_oversample(crd, self.pts,
                                        network=self.network,
                                        n_quad=self.n_quad)

        # a decoder with batch normalisation, left in training mode, is evaluated without altering its statistics
        network = torch.nn.Sequential()
        network.norm = torch.nn.BatchNorm1d(self.latent_dim)
        network.inner = self.network
        network.decode = lambda z: network.inner.decode(network.norm(z))
        network.train()
        mean_before = network.norm.running_mean.clone()
        result = pullback_oversample(crd, self.pts, network=network, n_quad=self.n_quad)
        self.assertTrue(torch.equal(mean_before, network.norm.running_mean))
        self.assertEqual(reference.shape, result.shape)


class Test_PullbackStepLengths(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.n_atoms = 8
        self.network = NonlinearDecoderNet(2, self.n_atoms)
        self.xvals = np.linspace(-1.5, 1.5, 6)
        self.yvals = np.linspace(-1.0, 2.0, 5)
        self.steps = ((1, 0), (0, 1), (1, 1), (1, -1))

    def drmsd(self, network, z1, z2):
        return float(_consecutive_drmsd_gaps(network, np.array([z1, z2]), self.n_atoms)[0])

    def test_lengths_are_drmsd_between_neighbouring_cells(self):
        lengths = pullback_step_lengths(self.xvals, self.yvals, self.network)
        self.assertEqual(lengths.shape, (6, 5, 4))
        for x in range(6):
            for y in range(5):
                for k, (sx, sy) in enumerate(self.steps):
                    inside = x + sx < 6 and 0 <= y + sy < 5
                    if not inside:
                        self.assertTrue(np.isnan(lengths[x, y, k]))
                        continue

                    expected = self.drmsd(self.network, [self.xvals[x], self.yvals[y]],
                                          [self.xvals[x + sx], self.yvals[y + sy]])
                    self.assertAlmostEqual(lengths[x, y, k], expected, places=5)

    def test_batches_do_not_alter_result(self):
        one = pullback_step_lengths(self.xvals, self.yvals, self.network, batch_size=1)
        two = pullback_step_lengths(self.xvals, self.yvals, self.network, batch_size=2)
        every = pullback_step_lengths(self.xvals, self.yvals, self.network, batch_size=64)
        self.assertTrue(np.allclose(one, two, rtol=1e-5, equal_nan=True))
        self.assertTrue(np.allclose(one, every, rtol=1e-5, equal_nan=True))

    def test_stdval_scales_lengths(self):
        lengths = pullback_step_lengths(self.xvals, self.yvals, self.network)
        scaled = pullback_step_lengths(self.xvals, self.yvals, self.network, stdval=3.0)
        self.assertTrue(np.allclose(scaled, 3.0 * lengths, rtol=1e-5, equal_nan=True))

    def test_atoms_beyond_n_atoms_are_ignored(self):
        padded = PaddedDecoderNet(self.network)
        reference = pullback_step_lengths(self.xvals, self.yvals, self.network)
        restricted = pullback_step_lengths(self.xvals, self.yvals, padded, n_atoms=self.n_atoms)
        everything = pullback_step_lengths(self.xvals, self.yvals, padded)
        self.assertTrue(np.allclose(reference, restricted, rtol=1e-5, equal_nan=True))
        self.assertFalse(np.allclose(reference, everything, rtol=1e-2, equal_nan=True))

    def test_shortest_path_has_lowest_drmsd_length(self):
        # with steepness 0, the path found has no longer a summed dRMSD than the straightest one
        xvals = np.linspace(-2.0, 2.5, 12)
        yvals = np.linspace(-1.5, 1.5, 12)
        lengths = pullback_step_lengths(xvals, yvals, self.network)
        flat = np.zeros((12, 12))

        def drmsd_length(traj):
            return float(_consecutive_drmsd_gaps(self.network, traj, self.n_atoms).sum())

        for start, end in (((0, 0), (11, 11)), ((1, 9), (10, 2)), ((0, 6), (11, 5))):
            geodesic = get_path(start, end, flat, xvals, yvals, smooth=1, steepness=0.0, step_lengths=lengths)[0]
            straight = get_path(start, end, flat, xvals, yvals, smooth=1, steepness=0.0)[0]
            self.assertLessEqual(drmsd_length(geodesic), drmsd_length(straight) + 1e-5)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            pullback_step_lengths(self.xvals, self.yvals, self.network, batch_size=0)

    def decoded_grid(self):
        # structures decoded at every cell of the grid, indexed as [x, y]
        crd = np.array([[[x, y] for y in self.yvals] for x in self.xvals], dtype=np.float32).reshape(-1, 2)
        with torch.no_grad():
            decoded = self.network.decode(torch.as_tensor(crd))

        return decoded.reshape(len(self.xvals), len(self.yvals), self.n_atoms, 3)

    def test_decoded_structures_give_same_lengths(self):
        reference = pullback_step_lengths(self.xvals, self.yvals, self.network, stdval=2.0)
        grid = self.decoded_grid()
        from_tensor = structure_step_lengths(grid, stdval=2.0, batch_size=2)
        from_array = structure_step_lengths(grid.numpy(), stdval=2.0, batch_size=64)
        self.assertTrue(np.allclose(reference, from_tensor, rtol=1e-5, equal_nan=True))
        self.assertTrue(np.allclose(reference, from_array, rtol=1e-5, equal_nan=True))

    def test_progress_is_reported(self):
        calls = []

        def progress(done, total):
            calls.append((done, total))

        pullback_step_lengths(self.xvals, self.yvals, self.network, progress=progress)
        self.assertEqual(calls, [(x + 1, len(self.xvals)) for x in range(len(self.xvals))])

        calls.clear()
        structure_step_lengths(self.decoded_grid(), progress=progress)
        self.assertEqual(calls, [(x + 1, len(self.xvals)) for x in range(len(self.xvals))])

    def test_invalid_structures(self):
        grid = self.decoded_grid()
        with self.assertRaises(ValueError):
            structure_step_lengths(grid.reshape(-1, self.n_atoms, 3))

        with self.assertRaises(ValueError):
            structure_step_lengths(grid, batch_size=0)


if __name__ == "__main__":
    unittest.main()

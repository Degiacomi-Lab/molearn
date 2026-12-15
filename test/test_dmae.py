"""DMAE model and DMAE_Trainer: shapes, invariance, data checks, training and checkpoints."""
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from molearn.data import PDBData  # noqa: E402
from molearn.models import DMAE  # noqa: E402
from molearn.trainers import DMAE_Trainer, DMAE_Trainer_Config  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def murd_data(atoms=("N", "CA", "C", "O"), standardise=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = PDBData(filename=os.path.join(HERE, "MurD_test.dcd"),
                    topology=os.path.join(HERE, "MurD_test_topo.pdb"),
                    atoms=list(atoms), fix_terminal=True, standardise=standardise)
        d.prepare_dataset()
    return d


def random_rotation(seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g))
    return q * torch.sign(torch.det(q))


class TestDMAEModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = torch.as_tensor(murd_data().dataset, dtype=torch.float32)[:4]
        torch.manual_seed(0)
        cls.model = DMAE(n_res=cls.X.shape[1] // 4, latent_dim=3, dim=32, heads=4,
                         n_layers=1, width=32, n_blocks=1, d_max=90.0,
                         mean_structure=cls.X.mean(0)).eval()

    def test_shapes(self):
        with torch.no_grad():
            z = self.model.encode(self.X)
            self.assertEqual(tuple(z.shape), (4, 3))
            out = self.model.decode(z)
            self.assertEqual(tuple(out.shape), tuple(self.X.shape))
            # the latent layouts used by MolearnAnalysis decode identically
            self.assertTrue(torch.equal(out, self.model.decode(z[:, None, :])))
            self.assertTrue(torch.equal(out, self.model.decode(z[:, :, None])))

    def test_rigid_motion_invariance(self):
        x2 = self.X @ random_rotation().T + torch.tensor([5.0, -3.0, 12.0])
        with torch.no_grad():
            self.assertTrue(torch.allclose(self.model.encode(self.X), self.model.encode(x2),
                                           atol=1e-3))

    def test_protein_shorter_than_seed_len(self):
        model = DMAE(n_res=10, latent_dim=2, dim=32, heads=4, n_layers=1, width=32,
                     n_blocks=1, d_max=30.0).eval()
        self.assertEqual(model.decoder.seed_len, 10)
        with torch.no_grad():
            out = model.decode(torch.zeros(2, 2))
        self.assertEqual(tuple(out.shape), (2, 40, 3))

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            DMAE(n_res=10)                                   # d_max missing
        with self.assertRaises(ValueError):
            self.model.encode(self.X[:, :-4])                # one residue short


class TestDMAETrainer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_rejects_standardised_data(self):
        with self.assertRaises(ValueError):
            DMAE_Trainer().set_data(murd_data(standardise=True), batch_size=4)

    def test_rejects_other_atom_selection(self):
        with self.assertRaises(ValueError):
            DMAE_Trainer().set_data(murd_data(atoms=("N", "CA", "CB", "C", "O")), batch_size=4)

    def test_staged_protocol_checkpoint_and_warm_start(self):
        data = murd_data()
        tr = DMAE_Trainer(DMAE_Trainer_Config(amp=False), json_log=True)
        tr.set_data(data, batch_size=4, manual_seed=25, num_workers=0)
        self.assertIsNotNone(tr.config.band_k)            # filled from the measurement
        tr.set_autoencoder(DMAE, latent_dim=2, dim=32, n_layers=1, width=32, n_blocks=1)
        self.assertAlmostEqual(tr.autoencoder.encoder.rbf.centres[-1].item(),
                               tr.measured["d_max"], places=4)
        tr.prepare_optimiser()
        tr.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(tr.optimiser, T_max=3)
        kw = dict(log_folder=self.tmp, checkpoint_folder=self.tmp, verbose=False)

        # warm-up: zero-weight terms are not computed
        tr.update_hyperparameters(w_fape=0.0, w_rama=0.0, w_clash=0.0, w_extrap=0.0)
        tr.run(epochs=1, log_filename="log0.dat", **kw)
        log0 = json.loads(open(os.path.join(self.tmp, "log0.dat")).readline())
        self.assertIn("train_spread", log0)
        for key in ("train_fape_residue", "train_rama", "train_clash", "train_extrap"):
            self.assertNotIn(key, log0)
        lr_after_warmup = tr.optimiser.param_groups[0]["lr"]
        self.assertLess(lr_after_warmup, 3e-4)            # the scheduler stepped

        # full objective at a constant learning rate, capped by max_epochs
        tr.update_hyperparameters(w_fape=1.0, w_rama=1.0, w_clash=4.0, w_extrap=1.0)
        tr.scheduler = None
        res = tr.run_until_converge(patience=10, max_epochs=2, log_filename="log1.dat", **kw)
        self.assertEqual(res.epochs_run, 2)
        logs = [json.loads(line) for line in open(os.path.join(self.tmp, "log1.dat"))]
        for key in ("valid_dm", "valid_rama", "valid_clash", "valid_output_std",
                    "train_extrap", "train_sat"):
            self.assertIn(key, logs[-1])
        self.assertEqual(tr.optimiser.param_groups[0]["lr"], lr_after_warmup)
        with self.assertRaises(ValueError):
            tr.update_hyperparameters(not_a_weight=1.0)

        # the best checkpoint of the last stage rebuilds the model
        ck = torch.load(res.best_checkpoint, weights_only=True)
        self.assertEqual(ck["arch"], "dmae")
        self.assertEqual(ck["config"]["w_extrap"], 1.0)
        model = DMAE.from_checkpoint(res.best_checkpoint)
        x = torch.as_tensor(data.dataset[:2], dtype=torch.float32)
        tr.load_checkpoint("best", self.tmp, load_optimiser=False)
        tr.autoencoder.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(x), tr.autoencoder.cpu()(x)))

        warm = DMAE_Trainer(DMAE_Trainer_Config(amp=False))
        warm.set_data(data, batch_size=4, manual_seed=25, num_workers=0)
        warm.init_from(res.best_checkpoint)
        self.assertEqual(warm.epoch, 0)
        warm.prepare_optimiser()
        out = os.path.join(self.tmp, "warm")
        r = warm.run(epochs=1, log_folder=out, checkpoint_folder=out, verbose=False)
        self.assertTrue(os.path.exists(r.best_checkpoint))

if __name__ == "__main__":
    unittest.main()

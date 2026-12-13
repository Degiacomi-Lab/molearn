"""ConvDM_AE and its deprecated DistanceMatrix_AE aliases."""
import os
import sys
import unittest
import warnings

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from molearn.models import ConvDM_AE, DistanceMatrix_AE  # noqa: E402
from molearn.trainers import (ConvDM_AE_Trainer_Config,  # noqa: E402
                              DistanceMatrix_AE_Trainer_Config)


class TestConvDMAE(unittest.TestCase):
    def test_round_trip_shape(self):
        model = ConvDM_AE(dm_dim=40, latent_dim=2)
        x = torch.randn(3, 40, 3)
        self.assertEqual(tuple(model.decode(model.encode(x)).shape), (3, 40, 3))

    def test_deprecated_aliases(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            old = DistanceMatrix_AE(dm_dim=40, latent_dim=2)
            cfg = DistanceMatrix_AE_Trainer_Config(dm_weight=2.0)
        self.assertTrue(all(issubclass(w.category, DeprecationWarning) for w in caught))
        self.assertEqual(len(caught), 2)
        self.assertIsInstance(old, ConvDM_AE)
        self.assertIsInstance(cfg, ConvDM_AE_Trainer_Config)
        self.assertEqual(cfg.dm_weight, 2.0)
        # an old model's weights load into the new class
        ConvDM_AE(dm_dim=40, latent_dim=2).load_state_dict(old.state_dict())


if __name__ == "__main__":
    unittest.main()

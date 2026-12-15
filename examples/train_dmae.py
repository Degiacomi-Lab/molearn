"""Train the distance-matrix autoencoder DMAE with DMAE_Trainer.

The encoder reads the CA-CA distance matrix, so the training structures need no
superposition, and the decoder emits the N, CA, C and O atoms of every residue.

The protocol is set up here, by switching loss terms on between stages. Warming up with
the distance-matrix and spread terms only matters: started from random weights with every
term on, the decoder can settle on one structure for every latent vector.

Usage: ``python train_dmae.py [output_folder]`` (default ``DMAE_checkpoints``).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.abspath(os.pardir), "src"))
import torch

from molearn.data import PDBData
from molearn.models import DMAE
from molearn.trainers import DMAE_Trainer, DMAE_Trainer_Config


def main(out="DMAE_checkpoints"):
    ##### Load Data #####
    # DMAE needs the backbone atoms N, CA, C and O only, in Angstrom: no standardisation.
    data = PDBData(standardise=False)
    data.import_pdb(["./data/MurD_open.pdb", "./data/MurD_closed.pdb"])
    data.fix_terminal()
    data.atomselect(atoms=["N", "CA", "C", "O"])
    data.prepare_dataset()
    os.makedirs(out, exist_ok=True)
    data.write_statistics(os.path.join(out, "data_statistics.json"))  # mean 0, std 1
    print(f"{len(data.dataset)} frames, {data.dataset.shape[1] // 4} residues")

    ##### Prepare Trainer #####
    # The config holds the full objective. The distance-matrix loss scales and the
    # encoder's d_max are measured from the training split in set_data.
    config = DMAE_Trainer_Config(sat_alpha=0.5, seed=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = DMAE_Trainer(config, device=device)
    trainer.set_data(data, batch_size=32, validation_split=0.1, manual_seed=25)
    trainer.set_autoencoder(DMAE, latent_dim=2)
    n_params = sum(p.numel() for p in trainer.autoencoder.parameters())
    print(f"autoencoder: {n_params:,} parameters")
    trainer.prepare_optimiser(lr=3e-4, weight_decay=1e-5)
    trainer.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(trainer.optimiser,
                                                                   T_max=40)
    run_kwargs = dict(log_folder=out, checkpoint_folder=out, verbose=True)

    ##### Stage 0: distance matrix and spread only #####
    # Warm-up: the latent vector has to carry the conformation before the terms that a
    # single good structure satisfies are switched on.
    trainer.update_hyperparameters(w_fape=0.0, w_rama=0.0, w_clash=0.0, w_extrap=0.0)
    trainer.run(epochs=3, log_filename="log_stage0.dat", **run_kwargs)

    ##### Stage 1: local geometry and handedness #####
    trainer.update_hyperparameters(w_fape=1.0, w_rama=1.0)
    trainer.run(epochs=17, log_filename="log_stage1.dat", **run_kwargs)

    ##### Stage 2: sterics and the terms at sampled latent vectors #####
    # the full objective, at the learning rate the cosine schedule has reached
    trainer.update_hyperparameters(w_clash=4.0, w_extrap=1.0)
    trainer.scheduler = None
    result = trainer.run_until_converge(patience=8, max_epochs=80,
                                        log_filename="log_stage2.dat", **run_kwargs)
    print(result)

    # valid_output_std stays close to 0 A if every latent vector decodes to nearly the
    # same structure; train again with another seed if so
    print(f"final valid_output_std: {trainer.results_epoch['output_std']:.3f} A")

    ##### Best model of the last stage #####
    model = DMAE.from_checkpoint(result.best_checkpoint, device=device)
    print(f"reloaded {type(model).__name__} with latent_dim {model.latent_dim}")


if __name__ == "__main__":
    main(*sys.argv[1:2])

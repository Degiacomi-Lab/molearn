"""Train foldingnet with the OpenMM physics loss switched on, in stages.

The interpolation physics loss is the OpenMM energy of structures decoded at random points
between pairs of encoded training structures. Its weight, ``physics_inter_weight``, is 0
by default, so it has to be set explicitly. This script trains in three stages:

1. **Warm-up** (10 epochs, weight 0): reconstruction (MSE) only, so the decoder produces
   sensible structures before any energy is evaluated on them.
2. **Physics stage 1**: the weight is set so that the physics term starts at 10% of the
   MSE; trains until the validation loss has not improved for 16 epochs.
3. **Physics stage 2**: the same, starting at 50% of the MSE.

The weight is an absolute coefficient on an energy in kJ/mol, whose size depends on the
protein, the atom selection and the force field, so it is set from the measured losses
instead of being hard-coded:

    physics_inter_weight = share * mse_loss / inter_physics_loss

with both losses taken from the validation set at the end of the previous stage. The term
``physics_inter_weight * inter_physics_loss`` then equals ``share * mse_loss`` when the
stage begins and shrinks as the energy falls. 
``Trainer.get_scale`` is an alternative shown commented out below.

Run from this folder, with the training data extracted (see README.md).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.abspath(os.pardir), "src"))
from molearn.data import PDBData
from molearn.trainers import OpenMM_Physics_Trainer
from molearn.models.foldingnet import AutoEncoder
import torch

OUT = "foldingnet_physics_checkpoints"   # checkpoints and logs
SHARES = (0.1, 0.5)                      # physics term as a fraction of the MSE at the start of each stage


def main():
    ##### Load Data #####
    data = PDBData()
    data.import_pdb(["./data/MurD_open.pdb", "./data/MurD_closed.pdb"])
    data.fix_terminal()
    data.atomselect(atoms=["N", "CA", "CB", "C", "O"])
    data.prepare_dataset()                       # standardised coordinates (default)
    os.makedirs(OUT, exist_ok=True)
    data.write_statistics(os.path.join(OUT, "data_statistics.json"))   # mean and std, for analysis

    ##### Prepare Trainer #####
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = OpenMM_Physics_Trainer(device=device)
    trainer.set_data(data, batch_size=16, validation_split=0.1, manual_seed=25)
    trainer.prepare_physics(remove_NB=True)     # energy without non-bonded forces
    trainer.set_autoencoder(AutoEncoder, out_points=data.dataset.shape[1])
    trainer.prepare_optimiser()

    ##### Stage 0: reconstruction only #####
    trainer.run(epochs=10, log_filename="log_mse.dat",
                log_folder=OUT, checkpoint_folder=OUT, verbose=True)

    ##### Physics stages #####
    for i, share in enumerate(SHARES, start=1):
        # validation losses of the last epoch of the previous stage
        mse = trainer.results_epoch["mse_loss"]
        energy = trainer.results_epoch["inter_physics_loss"]
        weight = share * mse / energy

        # Alternative: Trainer.get_scale matches the orders of magnitude of the two losses,
        # weight = trainer.get_scale(ref_loss=mse, tar_loss=energy, scale_scale=share)

        trainer.update_hyperparameters(physics_inter_weight=weight)   # also starts a new stage
        print(f"\n=== physics stage {i}: physics_inter_weight = {weight:.3g} "
              f"(physics term = {share:.0%} of the MSE at the start)")
        trainer.run_until_converge(patience=16, log_filename=f"log_physics_{i}.dat",
                                   log_folder=OUT, checkpoint_folder=OUT, verbose=True)

    ##### Best model of the last stage #####
    trainer.load_checkpoint("best", checkpoint_folder=OUT)
    print(f"\nloaded the best checkpoint of the last stage from {OUT}")


if __name__ == "__main__":
    main()

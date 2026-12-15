# Training Examples

This folder contains example data, neural network parameters, and scripts demonstrating the usage and analysis of *Molearn*.

## Dataset

The folder `data` contains molecular dynamics (MD) simulation data of the protein MurD. For details, please see [this publication](
https://journals.aps.org/prx/abstract/10.1103/PhysRevX.11.011052).

#### Training data

The files `MurD_closed.tar.gz` and `MurD_open.tar.gz` contain 900 conformations each of MurD, generated with MD simulations of its closed and open state. Extracting these files will yield `MurD_closed.pdb` and `MurD_open.pdb`.

#### Test data

The file `MurD_closed_apo.tar.gz` contains 900 conformation of an MD simulation of MurD switching from the closed to the open state. Unzipping it will yield the file `MurD_closed_apo.pdb`. The files `5A5E_full.pdb` and `5A5E_full.pdb` are experimentally determined structures of two intermediates.

## Scripts

#### Training examples

* `train_foldingnet_withCB.py`: minimal example demonstrating how to load data, setup *foldingnet*, and train it. Atoms are selected as N, CA, CB, C and O. This script operates on training examples in the `data` folder and can be executed as-is (with training data extracted). It generates an output folder `foldingnet_checkpoints` containing checkpoint files and a log, plus a `data_statistics.json`.
The training process can take ~1 hour to converge on a NVIDIA RTX 3080. Adjust the batch size based on your own GPU.

* `train_foldingnet_physics.py`: the same data and model as `train_foldingnet_withCB.py`, trained with the OpenMM physics loss switched on. After 10 epochs of reconstruction only, two stages raise `physics_inter_weight`, set from the measured losses so that the physics term starts at 10% and then 50% of the MSE; each stage trains until the validation loss stops improving. Checkpoints and one log per stage go to `foldingnet_physics_checkpoints`. The script also shows, commented out, how to set the weight with `Trainer.get_scale` instead.

* `train_dmae.py`: trains the distance-matrix autoencoder `DMAE` with `DMAE_Trainer` on the same data, with atoms N, CA, C and O and no standardisation. The encoder reads the CA-CA distance matrix, so the structures need no superposition. The script sets up a three-stage protocol by switching loss terms on with `update_hyperparameters`: a warm-up with the distance-matrix and spread terms, then local geometry and handedness, then the full objective until the validation loss stops improving. Checkpoints, one log per stage and `data_statistics.json` (mean 0, std 1) go to `DMAE_checkpoints`, or to the folder given as the first argument.

* `train_conv_dm_ae_withCB.py`: the same data and atom selection as `train_foldingnet_withCB.py`, training the convolutional distance-matrix autoencoder `ConvDM_AE` with `ConvDM_AE_Trainer` (formerly `DistanceMatrix_AE` and `DistanceMatrix_AE_Trainer`; the old names still work but are deprecated). The encoder reads an inter-atomic distance matrix and the decoder emits Cartesian coordinates, so the model is invariant to rotation and translation by construction. Output goes to `ConvDM_AE_checkpoints`. It runs 3 epochs by default so the example finishes in about a minute; swap in `trainer.run_until_converge()` for a real model. 

* `example_subclassing_trainer.py`: several examples of subclassing molearn Trainer and adding/overloading features to it. This script is not intended to be used as-is, and is instead thought as an inspiration for creating your own Trainers.

#### Analysis example

* `analysis_example.ipynb`: example analysis notebook of a trained neural network. This notebook operates on the content of the `data` and `foldingnet_checkpoints` folders.


#### Data preprocessing

* `prepare_example.py`: demonstrates how to combine two trajectories in a single dataset using `Molearn.data.DataAssembler`. This script is not required for running the above training and analysis examples. This class is useful when you are pooling multiple trajectories, potentially with different topologies such as point mutations, into one dataset for model training. You may need to design your own preprocessing pipeline depending on your specific use case.
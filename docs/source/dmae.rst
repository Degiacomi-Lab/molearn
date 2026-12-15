DMAE
----

:class:`molearn.models.DMAE` is a distance-matrix autoencoder for generating protein
backbone conformations. It is trained on structures of a single protein, typically
molecular dynamics frames, and used generatively: latent vectors between and beyond those
of the training structures are decoded into new candidate backbones.

Representation and architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A backbone of ``R`` residues is given by its N, CA, C and O atoms, ``[4R, 3]`` in
Angstrom. The encoder receives it only through the CA-CA distance matrix, so the latent
vector is invariant to rotation and translation and the training structures need no
superposition.

* **Encoder.** Residues are the tokens of a transformer; each starts from a learned
  embedding of its sequence position. Every pairwise distance is expanded in Gaussian
  radial basis functions, whose centres are dense at short range and sparse at long range,
  and a small network maps that expansion to a per-head bias of the attention logits.
  Attention pooling and an MLP give the latent vector.
* **Decoder.** A linear layer maps the latent vector to a short sequence of features,
  which is upsampled to one feature vector per residue and refined by residual 1-D
  convolutions. A head shared by all residues emits the four backbone atoms of each
  residue, as a displacement from the mean training structure.

The last radial basis centre, ``d_max``, must exceed the largest CA-CA distance of the
protein, since distances far beyond it all map to the same feature vector.
:func:`molearn.loss_functions.loss_scales.measure` reads it from the training data.

Training objective
~~~~~~~~~~~~~~~~~~

A distance matrix is the same for a structure and its mirror image, and reconstruction
alone lets a decoder ignore its latent vector. :class:`molearn.trainers.DMAE_Trainer`
therefore combines:

* a CA distance-matrix loss with separate weights for local and non-local pairs and an
  annealed Huber threshold, all measured from the data
  (:mod:`molearn.loss_functions.backbone_losses`);
* a frame-scoped FAPE that constrains bond lengths, bond angles and omega but leaves the
  backbone torsions phi and psi free (:mod:`molearn.loss_functions.fape`);
* a pooled Ramachandran prior, which fixes handedness
  (:mod:`molearn.loss_functions.rama_prior`);
* a soft clash term;
* a spread term requiring reconstructions to differ at least as much as their inputs;
* at latent vectors sampled beyond pairs of encoded structures, template FAPE,
  Ramachandran and clash terms, plus a responsiveness term requiring the decoded structure
  to keep changing as the latent vector moves.

A term whose weight is 0 is skipped. The config holds the full objective, and a training
script sets up the protocol by changing weights with ``update_hyperparameters`` between
calls to ``run`` or ``run_until_converge``. Start with the distance-matrix and spread terms
only: from random weights with every term on, the decoder can settle on one structure for
every latent vector.

Usage
~~~~~

.. code-block:: python

    from molearn.data import PDBData
    from molearn.models import DMAE
    from molearn.trainers import DMAE_Trainer, DMAE_Trainer_Config

    data = PDBData(filename="traj.dcd", topology="topology.pdb",
                   atoms=["N", "CA", "C", "O"], fix_terminal=True, standardise=False)
    data.prepare_dataset()

    trainer = DMAE_Trainer(DMAE_Trainer_Config())
    trainer.set_data(data, batch_size=32, manual_seed=25)
    trainer.set_autoencoder(DMAE, latent_dim=2)
    trainer.prepare_optimiser()
    kw = dict(checkpoint_folder="dmae", log_folder="dmae")

    # warm-up with the distance-matrix and spread terms, then the full objective
    trainer.update_hyperparameters(w_fape=0, w_rama=0, w_clash=0, w_extrap=0)
    trainer.run(epochs=3, **kw)
    trainer.update_hyperparameters(w_fape=1, w_rama=1, w_clash=4, w_extrap=1)
    result = trainer.run_until_converge(patience=8, max_epochs=80, **kw)

    model = DMAE.from_checkpoint(result.best_checkpoint)

To continue training a model on new data, call ``trainer.init_from(checkpoint)`` in place
of ``set_autoencoder`` and skip the warm-up. ``examples/train_dmae.py`` is a complete script
with a three-stage protocol and a cosine learning-rate schedule.

``ConvDM_AE`` (formerly ``DistanceMatrix_AE``) is the earlier convolutional
distance-matrix autoencoder that DMAE replaces; it remains available with its trainer,
``ConvDM_AE_Trainer``.

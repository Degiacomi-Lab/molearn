import torch
from molearn.loss_functions import TorchProteinEnergy
from .trainer import Trainer
import warnings


class Torch_Physics_Trainer(Trainer):
    '''
    Torch_Physics_Trainer subclasses Trainer and replaces the valid_step and train_step.
    An extra 'physics_loss' (bonds, angles, and torsions) is calculated using pytorch.
    To use this trainer requires the additional step of calling :func: `prepare_physics <molearn.trainers.Torch_Physics_Trainer>`.
    '''
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def prepare_physics(self, physics_scaling_factor=0.1):
        '''
        Create ``self.physics_loss`` object from :func:`loss_functions.TorchProteinEnergy <molearn.loss_functions.TorchProteinEnergy>`
        Needs ``self.std``, ``self._data`` to have been set with :func:`Trainer.set_data <molearn.trainer.Trainer.set_data>`
        :param float physics_scaling_factor: (default: 0.1) scaling factor saved to ``self.psf`` that is used in :func: `train_step <molearn.trainers.Torch_Physics_Trainer.train_step>` It will control the relative importance of mse_loss and physics_loss in training.
        '''
        self.psf = physics_scaling_factor
        self.physics_loss = TorchProteinEnergy(self._data.dataset[0]*self.std, pdb_atom_names=self._data.get_atominfo(), device=self.device, method='roll')

    def common_physics_step(self, batch, latent):
        '''
        Called from both :func:`train_step <molearn.trainers.Torch_Physics_Trainer.train_step>` and :func:`valid_step <molearn.trainers.Torch_Physics_Trainer.valid_step>`.
        Takes random interpolations between adjacent samples latent vectors. These are decoded (decoded structures saved as ``self._internal['generated'] = generated if needed elsewhere) and the energy terms calculated with ``self.physics_loss``.

        :param torch.Tensor batch: tensor of shape [batch_size, n_atoms, 3]. Give access to the mini-batch of structures. This is used to determine ``n_atoms``
        :param torch.Tensor latent: tensor with the encoded vectors of the mini-batch, batch_size along its first axis.
        '''
        n_pairs = len(batch) // 2
        if n_pairs == 0:
            # a single structure has no neighbour to interpolate with
            zero = torch.zeros((), device=batch.device)
            return {'physics_loss': zero, 'bond_energy': zero, 'angle_energy': zero, 'torsion_energy': zero}

        # one random weight per pair, whatever the number of axes of the latent vectors
        alpha_shape = [n_pairs] + [1] * (latent.dim() - 1)
        alpha = torch.rand(alpha_shape).type_as(latent)
        latent_interpolated = (1-alpha)*latent[:-1:2] + alpha*latent[1::2]
        generated = self.autoencoder.decode(latent_interpolated)[:, :batch.size(1), :]
        bond, angle, torsion = self.physics_loss._roll_bond_angle_torsion_loss(generated*self.std)
        n = len(generated)
        bond/=n
        angle/=n
        torsion/=n
        all_terms = torch.stack([bond, angle, torsion])
        
        if torch.isinf(all_terms).any():
            inf_mask = torch.isinf(all_terms)
            inf_names = ["bond", "angle", "torsion"]
            bad_terms = [name for name, bad in zip(inf_names, inf_mask.tolist()) if bad]
            warnings.warn(
                f"Infinite physics energies detected in common_physics_step: {', '.join(bad_terms)}. "
                "Replacing inf values with 1e35.",
                RuntimeWarning,
                stacklevel=2,
            )
            all_terms = torch.where(inf_mask, torch.full_like(all_terms, 1e35), all_terms)
        total_physics = all_terms.nansum()

        return {'physics_loss':total_physics, 'bond_energy':bond, 'angle_energy':angle, 'torsion_energy':torsion}

    def train_step(self, batch):
        '''
        This method overrides :func:`Trainer.train_step <molearn.trainers.Trainer.train_step>` and adds an additional 'Physics_loss' term.

        Mse_loss and physics loss are summed (``Mse_loss + scale*physics_loss``)with a scaling factor ``self.psf*mse_loss/Physics_loss``. Mathematically this cancels out the physics_loss and the final loss is (1+self.psf)*mse_loss. However because the scaling factor is calculated within a ``torch.no_grad`` context manager the gradients are not computed.
        This is essentially the same as scaling the physics_loss with any arbitary scaling factor but in this case simply happens to be exactly proportional to the ration of Mse_loss and physics_loss in every step. 

        Called from :func:`Trainer.train_epoch <molearn.trainers.Trainer.train_epoch>`.

        :param torch.Tensor batch: tensor shape [Batch size, Number of Atoms, 3]. A mini-batch of protein frames normalised. To recover original data multiple by ``self.std``.
        :returns: Return loss. The dictionary must contain an entry with key ``'loss'`` that :func:`self.train_epoch <molearn.trainers.Trainer.train_epoch>` will call ``result['loss'].backwards()`` to obtain gradients.
        :rtype: dict
        ''' 
        results = self.common_step(batch)
        results.update(self.common_physics_step(batch, self._internal['encoded']))
        results['loss'] = self._get_loss(results)
        return results

    def _get_loss(self, results):
        '''
        Sum of mse_loss and physics_loss, the latter scaled to ``self.psf`` times the mse_loss of the same batch. No gradient flows through the scaling factor.

        :param dict results: losses of a batch, with entries ``'mse_loss'`` and ``'physics_loss'``
        :returns: the loss, a tensor holding a single value
        '''
        with torch.no_grad():
            scale = self.psf*results['mse_loss']/(results['physics_loss']+1e-5)
        return results['mse_loss']+scale*results['physics_loss']

    def valid_step(self, batch):
        '''
        This method overrides :func:`Trainer.valid_step <molearn.trainers.Trainer.valid_step>` and adds an additional 'Physics_loss' term.

        The loss combines mse_loss and physics_loss as in :func:`train_step <molearn.trainers.Torch_Physics_Trainer.train_step>`.

        Called from super class :func:`Trainer.valid_epoch<molearn.trainer.Trainer.valid_epoch>` on every mini-batch.

        :param torch.Tensor batch: Tensor of shape [Batch size, Number of Atoms, 3]. A mini-batch of protein frames normalised. To recover original data multiple by ``self.std``.
        :returns:  Return loss. The dictionary must contain an entry with key ``'loss'`` that will be the score via which the best checkpoint is determined.
        :rtype: dict

        '''
        results = self.common_step(batch)
        results.update(self.common_physics_step(batch, self._internal['encoded']))
        results['loss'] = self._get_loss(results)
        return results


if __name__=='__main__':
    pass

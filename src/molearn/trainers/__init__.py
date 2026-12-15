# Copyright (c) 2022 Samuel C. Musson
#
# Molearn is free software ;
# you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation ;
# either version 2 of the License, or (at your option) any later version.
# Molightning is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY ;
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with molightning ;
# if not, write to the Free Software Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307 USA.
"""
trainers holds classes for training networks
"""

import warnings

from .trainer import FitResult, Trainer, TrainerProgress, TrainingFailure
from .torch_physics_trainer import Torch_Physics_Trainer
from .dmae_trainer import DMAE_Trainer, DMAE_Trainer_Config


class RaiseErrorOnInit:
    module = 'unknown module is creating an ImportError'
    def __init__(self,*args, **kwargs):
        raise ImportError(f'{self.module}. Therefore {self.__class__.__name__} can not be used')
try:
    from .openmm_physics_trainer import OpenMM_Physics_Trainer
except ImportError as e:
    warnings.warn(f"{e}. OpenMM or openmmtorchplugin are not installed. If this is needed please install with `mamba install -c conda-forge openmmtorchplugin=1.1.3 openmm`")
    OpenMM_Physics_Trainer = RaiseErrorOnInit
    OpenMM_Physics_Trainer.module = "OpenMM or openmmtorchplugin are not installed"
try:
    from .conv_dm_ae_trainer import (ConvDM_AE_Trainer, ConvDM_AE_Trainer_Config,
                                     DistanceMatrix_AE_Trainer,
                                     DistanceMatrix_AE_Trainer_Config)
except ImportError as e:
    warnings.warn(f"{e}. ConvDM_AE_Trainer requires OpenMM for its physics term.")
    ConvDM_AE_Trainer = RaiseErrorOnInit
    ConvDM_AE_Trainer.module = "OpenMM is not installed"
    DistanceMatrix_AE_Trainer = ConvDM_AE_Trainer

try:
    from .sinkhorn_trainer import Sinkhorn_Trainer
except ImportError as e:
    warnings.warn(f"{e}. sinkhorn is not installed. If this is needed please install with `pip install geomloss`")
    Sinkhorn_Trainer = RaiseErrorOnInit
    Sinkhorn_Trainer.module = "geomloss is not installed"

__all__ = [
    "Trainer",
    "TrainerProgress",
    "FitResult",
    "TrainingFailure",
    "Torch_Physics_Trainer",
    "DMAE_Trainer",
    "DMAE_Trainer_Config",
    "OpenMM_Physics_Trainer",
    "Sinkhorn_Trainer",
    "ConvDM_AE_Trainer",
    "ConvDM_AE_Trainer_Config",
    # deprecated aliases of ConvDM_AE_Trainer and ConvDM_AE_Trainer_Config
    "DistanceMatrix_AE_Trainer",
    "DistanceMatrix_AE_Trainer_Config",
]


'''
Order Learning for Masked Diffusion Models

A framework for experimenting with order learning in MDM,
following the LLaDA code style.
'''

from .models import SmallMDM, OrderPolicy
from .objectives import InformationGainObjective
from .trainer import Trainer, TrainingConfig

__version__ = '0.1.0'

__all__ = [
    'SmallMDM',
    'OrderPolicy',
    'InformationGainObjective',
    'Trainer',
    'TrainingConfig'
]

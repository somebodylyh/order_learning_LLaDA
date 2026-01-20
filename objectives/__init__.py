from .info_gain import (
    # Core functions
    compute_entropy,
    compute_info_gain,
    # Main objectives
    InformationGainObjective,
    PredictionAccuracyObjective,
    # Combined loss
    compute_total_loss,
    # Model utilities
    detach_model_for_policy_training,
    restore_model_gradients,
    ModelFreezeContext,
    # Legacy
    EntropyObjective,
)

__all__ = [
    # Core functions
    'compute_entropy',
    'compute_info_gain',
    # Main objectives
    'InformationGainObjective',
    'PredictionAccuracyObjective',
    # Combined loss
    'compute_total_loss',
    # Model utilities
    'detach_model_for_policy_training',
    'restore_model_gradients',
    'ModelFreezeContext',
    # Legacy
    'EntropyObjective',
]

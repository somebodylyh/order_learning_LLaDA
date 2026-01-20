from .pipeline import (
    TrainingConfig,
    OrderLearningTrainer,
    SimpleLogger,
    main,
)

# Backward compatibility alias
Trainer = OrderLearningTrainer

__all__ = [
    'TrainingConfig',
    'OrderLearningTrainer',
    'Trainer',  # Alias for backward compatibility
    'SimpleLogger',
    'main',
]

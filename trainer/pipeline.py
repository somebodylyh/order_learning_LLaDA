'''
Training Pipeline for Order Learning Experiments

This module provides a two-stage training pipeline:
1. MDM Warmup: Train MDM with standard random masking
2. Policy Training: Freeze MDM, train Order Policy with information gain objective

Key Components:
- TrainingConfig: Configuration dataclass with all hyperparameters
- OrderLearningTrainer: Main trainer class with two-stage training
- Evaluation and analysis utilities
'''

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Local imports
from ..data import ArithmeticDataset, VOCAB
from ..models import (
    SmallMDM, MDMConfig, SingleSwapPolicy,
    get_temperature_schedule, TemperatureScheduler,
    count_parameters
)
from ..objectives import (
    InformationGainObjective, PredictionAccuracyObjective,
    compute_total_loss, compute_entropy,
    detach_model_for_policy_training, restore_model_gradients
)
from ..objectives.policy_gradient import compute_policy_loss_expected


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class TrainingConfig:
    '''Configuration for two-stage order learning training.'''

    # Data config
    n_train: int = 10000
    n_test: int = 1000
    max_val: int = 99
    seq_len: int = 16  # Total sequence length for dataset padding
    result_width: int = None  # Answer length, None for auto-calculate based on max_val
    batch_size: int = 64
    num_workers: int = 0

    # Model config
    vocab_size: int = 20
    hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    max_seq_len: int = 64
    mask_token_id: int = 1
    pad_token_id: int = 0
    position_embedding: str = 'sinusoidal'

    # Training config
    total_epochs: int = 100
    mdm_warmup_epochs: int = 30
    mdm_lr: float = 1e-3
    policy_lr: float = 1e-2
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eps: float = 1e-3

    # Policy training config
    temperature_start: float = 2.0
    temperature_end: float = 0.1
    temperature_schedule: str = 'exponential'
    lambda_contrastive: float = 0.1
    lambda_entropy: float = 0.01
    n_random_baselines: int = 3
    objective_type: str = 'info_gain'  # 'info_gain' or 'prediction_accuracy'

    # Logging config
    log_interval: int = 10
    eval_interval: int = 1
    save_interval: int = 10
    save_dir: str = './outputs'
    experiment_name: str = 'order_learning'
    use_wandb: bool = False
    wandb_project: str = 'order-learning'
    wandb_entity: Optional[str] = None

    # Device config
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        '''Convert config to dictionary.'''
        return asdict(self)

    def save(self, path: str):
        '''Save config to JSON file.'''
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'TrainingConfig':
        '''Load config from JSON file.'''
        with open(path, 'r') as f:
            data = json.load(f)
        return cls(**data)


# ============================================================================
# Simple Logger
# ============================================================================

class SimpleLogger:
    '''Simple logger that writes to console and file.'''

    def __init__(self, save_dir: str, name: str = 'train'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.log_file = os.path.join(save_dir, f'{name}.log')

    def info(self, msg: str):
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        log_msg = f'[{timestamp}] {msg}'
        print(log_msg)
        with open(self.log_file, 'a') as f:
            f.write(log_msg + '\n')

    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ''):
        '''Log metrics in a formatted way.'''
        metric_str = ', '.join([f'{k}={v:.4f}' for k, v in metrics.items()
                                if isinstance(v, (int, float))])
        self.info(f'{prefix}[Step {step}] {metric_str}')


# ============================================================================
# Trainer
# ============================================================================

class OrderLearningTrainer:
    '''
    Two-stage training pipeline for Order Learning.

    Stage 1 (MDM Warmup): Train MDM with standard random masking loss
    Stage 2 (Policy Training): Freeze MDM, train SingleSwapPolicy with info gain
    '''

    def __init__(self, config: TrainingConfig):
        '''
        Initialize trainer with configuration.

        Args:
            config: Training configuration.
        '''
        self.config = config
        self.device = torch.device(config.device)

        # Set random seed
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        # Create save directory
        self.save_dir = os.path.join(config.save_dir, config.experiment_name)
        os.makedirs(self.save_dir, exist_ok=True)

        # Initialize logger
        self.logger = SimpleLogger(self.save_dir)
        self.logger.info(f'Initializing OrderLearningTrainer')
        self.logger.info(f'Config: {config.to_dict()}')

        # Optional Weights & Biases logging
        self.wandb_run = None
        self.wandb = None
        if config.use_wandb:
            try:
                import wandb
            except ImportError as exc:
                raise ImportError(
                    "Weights & Biases is not installed. "
                    "Install it with: pip install wandb"
                ) from exc
            self.wandb = wandb
            self.wandb_run = wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.experiment_name,
                config=config.to_dict(),
            )

        # Save config
        config.save(os.path.join(self.save_dir, 'config.json'))

        # Initialize data
        self._init_data()

        # Initialize models
        self._init_models()

        # Initialize optimizers
        self._init_optimizers()

        # Initialize temperature scheduler
        policy_epochs = config.total_epochs - config.mdm_warmup_epochs
        self.temp_scheduler = TemperatureScheduler(
            t_start=config.temperature_start,
            t_end=config.temperature_end,
            total_epochs=max(1, policy_epochs),
            schedule=config.temperature_schedule
        )

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_acc = 0.0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'policy_loss': [],
            'swap_indices': [],
            'temperature': [],
        }

    def _init_data(self):
        '''Initialize datasets and data loaders.'''
        self.logger.info('Initializing datasets...')

        self.train_dataset = ArithmeticDataset(
            n_samples=self.config.n_train,
            max_val=self.config.max_val,
            seq_len=self.config.seq_len,
            result_width=self.config.result_width,
            seed=self.config.seed
        )
        self.test_dataset = ArithmeticDataset(
            n_samples=self.config.n_test,
            max_val=self.config.max_val,
            seq_len=self.config.seq_len,
            result_width=self.config.result_width,
            seed=self.config.seed + 1000
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers
        )

        # Get answer length from first sample
        sample = self.train_dataset[0]
        self.answer_len = sample['answer_length'].item()
        self.prompt_len = sample['prompt_length'].item()

        self.logger.info(f'Train samples: {len(self.train_dataset)}')
        self.logger.info(f'Test samples: {len(self.test_dataset)}')
        self.logger.info(f'Answer length: {self.answer_len}')

    def _init_models(self):
        '''Initialize MDM and Order Policy models.'''
        self.logger.info('Initializing models...')

        # MDM model
        mdm_config = MDMConfig(
            vocab_size=self.config.vocab_size,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            num_heads=self.config.num_heads,
            dropout=self.config.dropout,
            max_seq_len=self.config.max_seq_len,
            mask_token_id=self.config.mask_token_id,
            pad_token_id=self.config.pad_token_id,
            position_embedding=self.config.position_embedding,
            eps=self.config.eps
        )
        self.mdm = SmallMDM(config=mdm_config).to(self.device)

        # Order Policy (SingleSwapPolicy for answer region)
        self.policy = SingleSwapPolicy(seq_len=self.answer_len).to(self.device)

        self.logger.info(f'MDM parameters: {count_parameters(self.mdm):,}')
        self.logger.info(f'Policy parameters: {count_parameters(self.policy):,}')

    def _init_optimizers(self):
        '''Initialize optimizers.'''
        self.mdm_optimizer = optim.AdamW(
            self.mdm.parameters(),
            lr=self.config.mdm_lr,
            weight_decay=self.config.weight_decay
        )
        self.policy_optimizer = optim.AdamW(
            self.policy.parameters(),
            lr=self.config.policy_lr,
            weight_decay=self.config.weight_decay
        )

    # ========================================================================
    # Training Methods
    # ========================================================================

    def train(self) -> Dict[str, Any]:
        '''
        Main training loop with two stages.

        Returns:
            Dictionary with training results and final metrics.
        '''
        self.logger.info('=' * 60)
        self.logger.info('Starting training')
        self.logger.info(f'Total epochs: {self.config.total_epochs}')
        self.logger.info(f'MDM warmup epochs: {self.config.mdm_warmup_epochs}')
        self.logger.info('=' * 60)

        start_time = time.time()

        for epoch in range(self.epoch, self.config.total_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            if epoch < self.config.mdm_warmup_epochs:
                # Stage 1: MDM Warmup
                metrics = self._train_epoch_mdm(epoch)
                phase = 'MDM'
            else:
                # Stage 2: Policy Training
                policy_epoch = epoch - self.config.mdm_warmup_epochs
                self.temp_scheduler.set_epoch(policy_epoch)
                metrics = self._train_epoch_policy(epoch)
                phase = 'Policy'

            epoch_time = time.time() - epoch_start

            # Log epoch metrics
            self.logger.info(
                f'Epoch {epoch + 1}/{self.config.total_epochs} [{phase}] '
                f'({epoch_time:.1f}s) - '
                f'Loss: {metrics.get("loss", 0):.4f}'
            )
            self._wandb_log(
                {
                    'epoch': epoch + 1,
                    'train_loss': metrics.get('loss', 0.0),
                    'temperature': metrics.get('temperature', None),
                    'phase_is_policy': 1 if phase == 'Policy' else 0,
                },
                step=epoch + 1,
            )

            # Evaluate
            if (epoch + 1) % self.config.eval_interval == 0:
                eval_metrics = self.evaluate()
                self.logger.info(
                    f'  Eval - Loss: {eval_metrics["val_loss"]:.4f}, '
                    f'Accuracy: {eval_metrics["val_accuracy"]:.4f}'
                )
                self._wandb_log(
                    {
                        'epoch': epoch + 1,
                        'val_loss': eval_metrics['val_loss'],
                        'val_accuracy': eval_metrics['val_accuracy'],
                        'val_seq_accuracy': eval_metrics['val_seq_accuracy'],
                    },
                    step=epoch + 1,
                )

                # Track best model
                if eval_metrics['val_accuracy'] > self.best_val_acc:
                    self.best_val_acc = eval_metrics['val_accuracy']
                    self.save_checkpoint('best_model.pt')

            # Save checkpoint
            if (epoch + 1) % self.config.save_interval == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch + 1}.pt')

        total_time = time.time() - start_time
        self.logger.info('=' * 60)
        self.logger.info(f'Training complete in {total_time / 60:.1f} minutes')
        self.logger.info(f'Best validation accuracy: {self.best_val_acc:.4f}')
        self.logger.info('=' * 60)

        # Final save
        self.save_checkpoint('final_model.pt')

        # Analyze learned order
        analysis = self.analyze_learned_order()
        self.logger.info(f'Learned order analysis:')
        for k, v in analysis.items():
            self.logger.info(f'  {k}: {v}')

        if self.wandb_run:
            self.wandb_run.finish()

        return {
            'best_val_accuracy': self.best_val_acc,
            'final_epoch': self.epoch,
            'total_time': total_time,
            'history': self.history,
            'order_analysis': analysis,
        }

    def _wandb_log(self, metrics: Dict[str, Any], step: int) -> None:
        if not self.wandb_run:
            return
        cleaned = {k: v for k, v in metrics.items() if v is not None}
        self.wandb.log(cleaned, step=step)

    def _train_epoch_mdm(self, epoch: int) -> Dict[str, float]:
        '''
        Train MDM for one epoch with standard masking loss.

        Args:
            epoch: Current epoch number.

        Returns:
            Dictionary of averaged metrics.
        '''
        self.mdm.train()
        total_loss = 0.0
        total_samples = 0

        for batch_idx, batch in enumerate(self.train_loader):
            metrics = self._mdm_train_step(batch)
            total_loss += metrics['loss'] * batch['input_ids'].shape[0]
            total_samples += batch['input_ids'].shape[0]
            self.global_step += 1

            if (batch_idx + 1) % self.config.log_interval == 0:
                avg_loss = total_loss / total_samples
                self.logger.info(
                    f'  Batch {batch_idx + 1}/{len(self.train_loader)} - '
                    f'Loss: {avg_loss:.4f}'
                )

        avg_loss = total_loss / total_samples
        self.history['train_loss'].append(avg_loss)

        return {'loss': avg_loss}

    def _train_epoch_policy(self, epoch: int) -> Dict[str, float]:
        '''
        Train Order Policy for one epoch with MDM frozen.

        Args:
            epoch: Current epoch number.

        Returns:
            Dictionary of averaged metrics.
        '''
        # Freeze MDM
        detach_model_for_policy_training(self.mdm)
        self.mdm.eval()
        self.policy.train()

        total_loss = 0.0
        total_samples = 0
        all_swaps = []
        temperature = self.temp_scheduler.temperature

        for batch_idx, batch in enumerate(self.train_loader):
            metrics = self._policy_train_step(batch, temperature)
            total_loss += metrics['total_loss'] * batch['input_ids'].shape[0]
            total_samples += batch['input_ids'].shape[0]
            self.global_step += 1

            if 'swap_indices' in metrics:
                all_swaps.append(metrics['swap_indices'])

            if (batch_idx + 1) % self.config.log_interval == 0:
                avg_loss = total_loss / total_samples
                self.logger.info(
                    f'  Batch {batch_idx + 1}/{len(self.train_loader)} - '
                    f'Loss: {avg_loss:.4f}, Temp: {temperature:.3f}, '
                    f'Swap: {metrics.get("swap_indices", "N/A")}'
                )

        # Restore MDM gradients (for potential fine-tuning later)
        restore_model_gradients(self.mdm)

        avg_loss = total_loss / total_samples
        self.history['policy_loss'].append(avg_loss)
        self.history['temperature'].append(temperature)
        if all_swaps:
            self.history['swap_indices'].append(all_swaps[-1])

        return {
            'loss': avg_loss,
            'temperature': temperature,
            'most_likely_swap': self.policy.get_most_likely_swap(),
        }

    def _mdm_train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        '''
        Single MDM training step.

        Args:
            batch: Batch dictionary with 'input_ids', 'prompt_length', etc.

        Returns:
            Dictionary of metrics.
        '''
        input_ids = batch['input_ids'].to(self.device)
        prompt_lengths = batch['prompt_length'].to(self.device)

        # Forward and compute loss
        loss, info = self.mdm.compute_loss(input_ids, prompt_lengths)

        # Backward
        self.mdm_optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if self.config.grad_clip > 0:
            nn.utils.clip_grad_norm_(self.mdm.parameters(), self.config.grad_clip)

        self.mdm_optimizer.step()

        return info

    def _policy_train_step(
        self,
        batch: Dict[str, torch.Tensor],
        temperature: float
    ) -> Dict[str, float]:
        '''
        Single Policy training step.

        Args:
            batch: Batch dictionary.
            temperature: Current Gumbel-Softmax temperature.

        Returns:
            Dictionary of metrics.
        '''
        input_ids = batch['input_ids'].to(self.device)
        prompt_lengths = batch['prompt_length'].to(self.device)

        # Prepare masked input (mask answer region)
        masked_input = input_ids.clone()
        for i in range(input_ids.shape[0]):
            start = prompt_lengths[i].item()
            end = start + self.answer_len
            masked_input[i, start:end] = self.config.mask_token_id

        # Compute total loss (FIXED VERSION with proper gradient flow)
        total_loss, order, metrics = compute_policy_loss_expected(
            mdm_model=self.mdm,
            order_policy=self.policy,
            input_ids=masked_input,
            target_ids=input_ids,
            prompt_length=self.prompt_len,
            temperature=temperature,
            lambda_entropy=self.config.lambda_entropy,
            mask_token_id=self.config.mask_token_id,
            objective_type=self.config.objective_type,
            use_baseline=True
        )

        # Backward
        self.policy_optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping + logging
        if self.config.grad_clip > 0:
            grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.grad_clip)
            metrics['grad_norm'] = grad_norm.item()
        
        # Debug: log gradient info
        if hasattr(self.policy, 'swap_logits') and self.policy.swap_logits.grad is not None:
            metrics['swap_logits_grad_norm'] = self.policy.swap_logits.grad.norm().item()

        self.policy_optimizer.step()

        return metrics

    # ========================================================================
    # Evaluation Methods
    # ========================================================================

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        '''
        Evaluate model on test set.

        Returns:
            Dictionary of evaluation metrics.
        '''
        self.mdm.eval()

        total_loss = 0.0
        total_samples = 0
        correct_tokens = 0
        total_tokens = 0
        correct_sequences = 0

        for batch in self.test_loader:
            input_ids = batch['input_ids'].to(self.device)
            prompt_lengths = batch['prompt_length'].to(self.device)
            answer_lengths = batch['answer_length'].to(self.device)

            b = input_ids.shape[0]

            # Compute loss
            loss, _ = self.mdm.compute_loss(input_ids, prompt_lengths)
            total_loss += loss.item() * b
            total_samples += b

            # Generate and check accuracy
            for i in range(b):
                prompt = input_ids[i:i+1, :prompt_lengths[i]]
                gen_len = answer_lengths[i].item()

                generated = self.mdm.generate(
                    prompt, gen_length=gen_len, num_steps=max(1, gen_len // 2)
                )

                # Compare generated answer with ground truth
                pred_answer = generated[0, prompt_lengths[i]:prompt_lengths[i] + gen_len]
                true_answer = input_ids[i, prompt_lengths[i]:prompt_lengths[i] + gen_len]

                matches = (pred_answer == true_answer)
                correct_tokens += matches.sum().item()
                total_tokens += gen_len

                if matches.all():
                    correct_sequences += 1

        metrics = {
            'val_loss': total_loss / total_samples,
            'val_accuracy': correct_tokens / max(1, total_tokens),
            'val_seq_accuracy': correct_sequences / total_samples,
        }

        self.history['val_loss'].append(metrics['val_loss'])
        self.history['val_accuracy'].append(metrics['val_accuracy'])

        return metrics

    def analyze_learned_order(self) -> Dict[str, Any]:
        '''
        Analyze the learned unmasking order.

        Returns:
            Dictionary with analysis results.
        '''
        self.policy.eval()

        with torch.no_grad():
            # Get probability distribution
            probs = self.policy.get_swap_probs()

            # Most likely swap
            most_likely = self.policy.get_most_likely_swap()

            # Top-5 swaps
            top_swaps = self.policy.get_top_k_swaps(5)

            # Entropy of distribution
            entropy = self.policy.entropy().item()

            # Swap distribution matrix
            matrix = self.policy.get_swap_distribution_matrix()

            # Interpret positions semantically
            # For arithmetic: positions might be digits, operator, equals sign, etc.
            position_names = self._get_position_semantics()

        analysis = {
            'most_likely_swap': most_likely,
            'most_likely_swap_semantic': (
                position_names[most_likely[0]],
                position_names[most_likely[1]]
            ) if position_names else most_likely,
            'top_5_swaps': top_swaps,
            'distribution_entropy': entropy,
            'num_effective_swaps': (probs > 0.01).sum().item(),
        }

        # Save swap matrix for visualization
        matrix_path = os.path.join(self.save_dir, 'swap_matrix.pt')
        torch.save(matrix.cpu(), matrix_path)

        return analysis

    def _get_position_semantics(self) -> List[str]:
        '''
        Get semantic names for each position in the answer region.

        For arithmetic tasks like "A+B=C", the answer is "C" which might be
        multiple digits.

        Returns:
            List of position names, or empty list if not applicable.
        '''
        # For arithmetic dataset, answer positions are the result digits
        return [f'digit_{i}' for i in range(self.answer_len)]

    # ========================================================================
    # Checkpoint Methods
    # ========================================================================

    def save_checkpoint(self, filename: str):
        '''
        Save training checkpoint.

        Args:
            filename: Checkpoint filename.
        '''
        path = os.path.join(self.save_dir, filename)

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'best_val_acc': self.best_val_acc,
            'mdm_state_dict': self.mdm.state_dict(),
            'policy_state_dict': self.policy.state_dict(),
            'mdm_optimizer_state_dict': self.mdm_optimizer.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'history': self.history,
            'config': self.config.to_dict(),
        }

        torch.save(checkpoint, path)
        self.logger.info(f'Saved checkpoint to {path}')

    def load_checkpoint(self, path: str) -> int:
        '''
        Load training checkpoint.

        Args:
            path: Path to checkpoint file.

        Returns:
            Loaded epoch number.
        '''
        checkpoint = torch.load(path, map_location=self.device)

        self.mdm.load_state_dict(checkpoint['mdm_state_dict'])
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.mdm_optimizer.load_state_dict(checkpoint['mdm_optimizer_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.history = checkpoint.get('history', self.history)

        self.logger.info(f'Loaded checkpoint from {path} (epoch {self.epoch})')

        return self.epoch


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    '''Main entry point for training.'''
    import argparse

    parser = argparse.ArgumentParser(description='Order Learning Training')
    parser.add_argument('--config', type=str, help='Path to config JSON file')
    parser.add_argument('--n_train', type=int, default=10000)
    parser.add_argument('--n_test', type=int, default=1000)
    parser.add_argument('--total_epochs', type=int, default=100)
    parser.add_argument('--mdm_warmup_epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--save_dir', type=str, default='./outputs')
    parser.add_argument('--experiment_name', type=str, default='order_learning')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    # Load or create config
    if args.config:
        config = TrainingConfig.load(args.config)
    else:
        config = TrainingConfig(
            n_train=args.n_train,
            n_test=args.n_test,
            total_epochs=args.total_epochs,
            mdm_warmup_epochs=args.mdm_warmup_epochs,
            batch_size=args.batch_size,
            hidden_dim=args.hidden_dim,
            save_dir=args.save_dir,
            experiment_name=args.experiment_name,
            seed=args.seed,
        )

    # Create trainer and run
    trainer = OrderLearningTrainer(config)
    results = trainer.train()

    print('\nTraining Results:')
    print(f"  Best validation accuracy: {results['best_val_accuracy']:.4f}")
    print(f"  Learned swap: {results['order_analysis']['most_likely_swap']}")

    return results


# ============================================================================
# Module Exports
# ============================================================================

__all__ = [
    'TrainingConfig',
    'OrderLearningTrainer',
    'SimpleLogger',
    'main',
]


# ============================================================================
# Tests
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Testing Training Pipeline")
    print("=" * 60)

    # Quick test with small config
    config = TrainingConfig(
        n_train=100,
        n_test=20,
        total_epochs=5,
        mdm_warmup_epochs=2,
        batch_size=16,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        log_interval=5,
        eval_interval=1,
        save_interval=2,
        save_dir='./test_outputs',
        experiment_name='test_run',
    )

    print(f"\nConfig: {config.to_dict()}")

    # Create trainer
    print("\nCreating trainer...")
    trainer = OrderLearningTrainer(config)

    # Test MDM training step
    print("\n--- Testing MDM training step ---")
    batch = next(iter(trainer.train_loader))
    mdm_metrics = trainer._mdm_train_step(batch)
    print(f"  MDM metrics: {mdm_metrics}")

    # Test policy training step
    print("\n--- Testing Policy training step ---")
    detach_model_for_policy_training(trainer.mdm)
    policy_metrics = trainer._policy_train_step(batch, temperature=1.0)
    restore_model_gradients(trainer.mdm)
    print(f"  Policy metrics: {policy_metrics}")

    # Test evaluation
    print("\n--- Testing evaluation ---")
    eval_metrics = trainer.evaluate()
    print(f"  Eval metrics: {eval_metrics}")

    # Test full training (very short)
    print("\n--- Testing full training ---")
    results = trainer.train()
    print(f"  Results: best_acc={results['best_val_accuracy']:.4f}")
    print(f"  Learned swap: {results['order_analysis']['most_likely_swap']}")

    # Clean up test outputs
    import shutil
    if os.path.exists('./test_outputs'):
        shutil.rmtree('./test_outputs')

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

#!/usr/bin/env python
'''
Training entry point for Order Learning experiments.

Usage:
    python -m order_learning.scripts.train
    python -m order_learning.scripts.train --n_train 5000 --total_epochs 50
    python -m order_learning.scripts.train --config path/to/config.json
'''

import argparse
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from order_learning.trainer.pipeline import OrderLearningTrainer, TrainingConfig


def main():
    parser = argparse.ArgumentParser(description='Train Order Learning model')

    # Config file (JSON format)
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config JSON file')

    # Data config overrides
    parser.add_argument('--n_train', type=int, default=10000,
                        help='Number of training samples')
    parser.add_argument('--n_test', type=int, default=1000,
                        help='Number of test samples')
    parser.add_argument('--max_val', type=int, default=99,
                        help='Maximum operand value')
    parser.add_argument('--seq_len', type=int, default=16,
                        help='Total sequence length for dataset padding')
    parser.add_argument('--result_width', type=int, default=None,
                        help='Answer length (result width), None for auto-calculate based on max_val')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')

    # Model config overrides
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of transformer layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads')

    # Training config overrides
    parser.add_argument('--total_epochs', type=int, default=100,
                        help='Total number of epochs')
    parser.add_argument('--mdm_warmup_epochs', type=int, default=30,
                        help='Number of MDM warmup epochs')
    parser.add_argument('--mdm_lr', type=float, default=1e-3,
                        help='MDM learning rate')
    parser.add_argument('--policy_lr', type=float, default=1e-2,
                        help='Policy learning rate')

    # Logging config
    parser.add_argument('--save_dir', type=str, default='./outputs',
                        help='Save directory')
    parser.add_argument('--experiment_name', type=str, default='order_learning',
                        help='Experiment name')
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Logging interval (batches)')
    parser.add_argument('--eval_interval', type=int, default=1,
                        help='Evaluation interval (epochs)')
    parser.add_argument('--use_wandb', action='store_true',
                        help='Enable Weights & Biases logging')
    parser.add_argument('--wandb_project', type=str, default=None,
                        help='Weights & Biases project name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='Weights & Biases entity (team/user)')

    # Other
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Load or create config
    if args.config and os.path.exists(args.config):
        print(f"Loading config from: {args.config}")
        config = TrainingConfig.load(args.config)
        # Apply overrides from command line
        if args.n_train != 10000:
            config.n_train = args.n_train
        if args.n_test != 1000:
            config.n_test = args.n_test
        if args.seq_len != 16:
            config.seq_len = args.seq_len
        if args.result_width is not None:
            config.result_width = args.result_width
        if args.total_epochs != 100:
            config.total_epochs = args.total_epochs
        if args.save_dir != './outputs':
            config.save_dir = args.save_dir
        if args.experiment_name != 'order_learning':
            config.experiment_name = args.experiment_name
        if args.use_wandb:
            config.use_wandb = True
        if args.wandb_project:
            config.wandb_project = args.wandb_project
        if args.wandb_entity:
            config.wandb_entity = args.wandb_entity
    else:
        if args.config:
            print(f"Config file not found: {args.config}")
        print("Using command line arguments for configuration")
        config = TrainingConfig(
            # Data
            n_train=args.n_train,
            n_test=args.n_test,
            max_val=args.max_val,
            seq_len=args.seq_len,
            result_width=args.result_width,
            batch_size=args.batch_size,
            # Model
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            # Training
            total_epochs=args.total_epochs,
            mdm_warmup_epochs=args.mdm_warmup_epochs,
            mdm_lr=args.mdm_lr,
            policy_lr=args.policy_lr,
            # Logging
            save_dir=args.save_dir,
            experiment_name=args.experiment_name,
            log_interval=args.log_interval,
            eval_interval=args.eval_interval,
            use_wandb=args.use_wandb,
            wandb_project=args.wandb_project or 'order-learning',
            wandb_entity=args.wandb_entity,
            # Other
            seed=args.seed,
        )

    print("=" * 60)
    print("Order Learning Training")
    print("=" * 60)
    print(f"Config: {config.to_dict()}")

    # Create trainer
    trainer = OrderLearningTrainer(config)

    # Resume from checkpoint if specified
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    results = trainer.train()

    # Print final results
    print("\n" + "=" * 60)
    print("Training Results")
    print("=" * 60)
    print(f"Best validation accuracy: {results['best_val_accuracy']:.4f}")
    print(f"Learned swap: {results['order_analysis']['most_likely_swap']}")
    print(f"Total time: {results['total_time'] / 60:.1f} minutes")

    return results


if __name__ == '__main__':
    main()

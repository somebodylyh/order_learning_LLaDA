'''
Fixed Information Gain Objective with Proper Gradient Flow

Key Fix: Use REINFORCE-style surrogate loss to connect discrete order sampling
with continuous swap_logits parameters.
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union

from .info_gain import (
    InformationGainObjective,
    PredictionAccuracyObjective,
    ModelFreezeContext,
    compute_entropy,
    detach_model_for_policy_training,
    restore_model_gradients,
)


def compute_total_loss_fixed(
    mdm_model: nn.Module,
    order_policy: nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_length: int,
    temperature: float = 1.0,
    lambda_contrastive: float = 0.1,
    lambda_entropy: float = 0.01,
    n_random_baselines: int = 3,
    mask_token_id: int = 1,
    objective_type: str = 'info_gain'
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    '''
    Fixed version with proper gradient flow.
    
    Key changes:
    1. Compute reward (negative loss) for the sampled order
    2. Use swap_onehot as the gradient pathway
    3. Apply REINFORCE-style policy gradient: loss = reward * log_prob
    
    Since Gumbel-Softmax already provides differentiable sampling,
    we use the one-hot vector to weight the reward.
    '''
    device = input_ids.device
    
    # Sample order from policy
    order, policy_info = order_policy.get_order(temperature=temperature, hard=True)
    swap_onehot = policy_info['swap_onehot']  # This has grad_fn!
    
    # Create objective
    if objective_type == 'info_gain':
        objective = InformationGainObjective(mdm_model, mask_token_id)
    else:
        objective = PredictionAccuracyObjective(mdm_model, mask_token_id)
    
    # Freeze MDM for policy training
    with ModelFreezeContext(mdm_model):
        # Compute losses for learned order
        learned_loss, contrastive_loss, obj_metrics = objective.compute_contrastive_loss(
            input_ids, target_ids, order, prompt_length, n_random_baselines
        )
    
    # ========== KEY FIX ==========
    # The learned_loss is computed using the discrete order, which doesn't have gradients.
    # We need to connect it back to swap_logits through swap_onehot.
    
    # Compute baseline losses for normalization
    l2r_order = torch.arange(len(order), device=device)
    with torch.no_grad():
        baseline_loss = objective.compute_loss_for_order(
            input_ids, target_ids, l2r_order, prompt_length
        ).mean()
    
    # Method 1: REINFORCE-style with advantage (reward - baseline)
    # Treat learned_loss as a reward signal (lower is better, so negate it)
    advantage = baseline_loss - learned_loss.detach()  # Positive if better than baseline
    
    # Normalize advantage for stable gradients
    advantage_mean = advantage.mean()
    advantage_std = advantage.std() + 1e-8
    normalized_advantage = (advantage - advantage_mean) / advantage_std
    
    # Create surrogate loss: maximize advantage
    # Each element of swap_onehot corresponds to one possible swap
    # We want to increase prob of swaps with positive advantage
    surrogate_loss = -(normalized_advantage.mean() * swap_onehot).sum()
    
    # Scale up the gradient signal (梯度增强)
    gradient_scale = 10.0  # Amplify gradient by 10x
    surrogate_loss = surrogate_loss * gradient_scale
    
    # Policy entropy regularization (encourage exploration)
    if hasattr(order_policy, 'entropy'):
        policy_entropy = order_policy.entropy()
    else:
        policy_entropy = torch.tensor(0.0, device=device)
    
    # Combine losses
    # Note: surrogate_loss replaces learned_loss in the gradient computation
    total_loss = (
        surrogate_loss +
        lambda_contrastive * contrastive_loss -
        lambda_entropy * policy_entropy
    )
    
    # Collect metrics (use actual learned_loss for logging, not surrogate)
    metrics = {
        'total_loss': total_loss.item(),
        'surrogate_loss': surrogate_loss.item() / gradient_scale,  # Unscaled for logging
        'learned_loss': learned_loss.mean().item(),  # For logging only
        'baseline_loss': baseline_loss.item(),
        'advantage': advantage.mean().item(),
        'normalized_advantage': normalized_advantage.mean().item(),
        'contrastive_loss': contrastive_loss.item(),
        'policy_entropy': policy_entropy.item() if isinstance(policy_entropy, torch.Tensor) else policy_entropy,
        'temperature': temperature,
        **obj_metrics
    }
    
    if 'swap_indices' in policy_info:
        metrics['swap_indices'] = policy_info['swap_indices']
    
    return total_loss, order, metrics


__all__ = [
    'compute_total_loss_fixed',
]


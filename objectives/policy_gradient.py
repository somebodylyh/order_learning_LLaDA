'''
Policy Gradient Methods for Order Learning

This module implements proper gradient flow for discrete order sampling.

Key Insight:
    Since order selection is discrete (via argmax), we cannot backprop through it directly.
    Solution: Use policy gradient methods to connect the reward signal to the policy parameters.
    
Two Methods:
    1. REINFORCE with baseline (sample-based)
    2. Expected loss over all swaps (exhaustive, more stable)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from .info_gain import (
    InformationGainObjective,
    PredictionAccuracyObjective,
    ModelFreezeContext,
)


def compute_policy_loss_reinforce(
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
    objective_type: str = 'info_gain',
    gradient_scale: float = 10.0
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    '''
    REINFORCE-style policy gradient (sample-based).
    
    Pros: Simple, works with any order generation method
    Cons: High variance, slower convergence
    '''
    device = input_ids.device
    
    # Sample order from policy
    order, policy_info = order_policy.get_order(temperature=temperature, hard=True)
    swap_onehot = policy_info['swap_onehot']
    
    # Create objective
    if objective_type == 'info_gain':
        objective = InformationGainObjective(mdm_model, mask_token_id)
    else:
        objective = PredictionAccuracyObjective(mdm_model, mask_token_id)
    
    # Compute losses
    with ModelFreezeContext(mdm_model):
        learned_loss, contrastive_loss, obj_metrics = objective.compute_contrastive_loss(
            input_ids, target_ids, order, prompt_length, n_random_baselines
        )
    
    # Compute baseline (L2R)
    l2r_order = torch.arange(len(order), device=device)
    with torch.no_grad():
        baseline_loss = objective.compute_loss_for_order(
            input_ids, target_ids, l2r_order, prompt_length
        ).mean()
    
    # Advantage = baseline - learned (positive if better than baseline)
    advantage = (baseline_loss - learned_loss.detach()).mean()
    
    # REINFORCE surrogate loss
    surrogate_loss = -(advantage * swap_onehot).sum() * gradient_scale
    
    # Policy entropy
    policy_entropy = order_policy.entropy() if hasattr(order_policy, 'entropy') else torch.tensor(0.0, device=device)
    
    # Total loss
    total_loss = surrogate_loss - lambda_entropy * policy_entropy
    
    metrics = {
        'total_loss': total_loss.item() / gradient_scale,
        'surrogate_loss': surrogate_loss.item() / gradient_scale,
        'learned_loss': learned_loss.mean().item(),
        'baseline_loss': baseline_loss.item(),
        'advantage': advantage.item(),
        'policy_entropy': policy_entropy.item(),
        'temperature': temperature,
        **obj_metrics
    }
    
    if 'swap_indices' in policy_info:
        metrics['swap_indices'] = policy_info['swap_indices']
    
    return total_loss, order, metrics


def compute_policy_loss_expected(
    mdm_model: nn.Module,
    order_policy: nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_length: int,
    temperature: float = 1.0,
    lambda_entropy: float = 0.01,
    mask_token_id: int = 1,
    objective_type: str = 'info_gain',
    use_baseline: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    '''
    Expected loss over all possible swaps (exhaustive method).
    
    Pros: Low variance, stable gradients, faster convergence
    Cons: Requires evaluating all L*(L-1)/2 swaps (feasible for small L)
    
    This is the BEST method for SingleSwapPolicy!
    '''
    device = input_ids.device
    
    # Get policy probabilities
    probs = order_policy.get_swap_probs()  # Has grad_fn!
    
    # Create objective
    if objective_type == 'info_gain':
        objective = InformationGainObjective(mdm_model, mask_token_id)
    else:
        objective = PredictionAccuracyObjective(mdm_model, mask_token_id)
    
    # Compute loss for each possible swap
    all_swap_losses = []
    
    # Get base order
    from order_learning.models.order_policy import apply_swap_to_order
    base_order = torch.arange(order_policy.seq_len, device=device)
    
    with ModelFreezeContext(mdm_model):
        with torch.no_grad():  # No grad needed for individual evaluations
            for swap_idx, (i, j) in enumerate(order_policy._swap_pairs):
                # Create order for this swap
                order_ij = apply_swap_to_order(base_order, i, j)
                
                # Compute loss for this order
                loss_ij = objective.compute_loss_for_order(
                    input_ids, target_ids, order_ij, prompt_length
                ).mean()
                
                all_swap_losses.append(loss_ij)
    
    # Stack losses
    all_swap_losses = torch.stack(all_swap_losses)  # Shape: (num_swaps,)
    
    # Baseline (optional): use L2R loss for normalization
    if use_baseline:
        baseline_loss = all_swap_losses.mean().detach()
        normalized_losses = all_swap_losses - baseline_loss
    else:
        normalized_losses = all_swap_losses
    
    # Expected loss = sum(prob * loss) for all swaps
    # Since probs has grad_fn, this creates gradient flow!
    expected_loss = (probs * normalized_losses).sum()
    
    # Policy entropy regularization
    policy_entropy = order_policy.entropy() if hasattr(order_policy, 'entropy') else torch.tensor(0.0, device=device)
    
    # Total loss
    total_loss = expected_loss - lambda_entropy * policy_entropy
    
    # For logging, get the sampled order
    with torch.no_grad():
        sampled_order, sampled_info = order_policy.get_order(temperature=temperature, hard=True)
        sampled_swap_idx = sampled_info['swap_idx']
        sampled_loss = all_swap_losses[sampled_swap_idx]
    
    metrics = {
        'total_loss': total_loss.item(),
        'expected_loss': expected_loss.item(),
        'sampled_loss': sampled_loss.item(),
        'baseline_loss': baseline_loss.item() if use_baseline else all_swap_losses.mean().item(),
        'best_loss': all_swap_losses.min().item(),
        'worst_loss': all_swap_losses.max().item(),
        'policy_entropy': policy_entropy.item(),
        'temperature': temperature,
        'swap_indices': sampled_info['swap_indices'],
        'loss_std': all_swap_losses.std().item(),
    }
    
    return total_loss, sampled_order, metrics


__all__ = [
    'compute_policy_loss_reinforce',
    'compute_policy_loss_expected',
]


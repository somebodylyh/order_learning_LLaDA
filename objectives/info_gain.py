'''
Information Gain Objective for Order Learning

This module implements objectives for training the Order Policy based on
information-theoretic principles.

Core Idea:
    A good unmasking order should maximize information gain at each step,
    meaning it should reveal tokens that most reduce uncertainty about
    the remaining masked positions.

Key Components:
    - InformationGainObjective: Main objective based on entropy reduction
    - PredictionAccuracyObjective: Alternative based on prediction accuracy
    - compute_total_loss: Combined training objective for order policy

Mathematical Foundation:
    - Entropy: H(X) = -sum(p(x) * log(p(x)))
    - Information Gain: IG = H(before) - H(after)
    - Lower remaining entropy after unmasking = better order
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union


# ============================================================================
# Basic Entropy Functions
# ============================================================================

def compute_entropy(logits: torch.Tensor, dim: int = -1, eps: float = 1e-10) -> torch.Tensor:
    '''
    Compute entropy of a categorical distribution.

    Args:
        logits: Logits of shape (..., num_classes).
        dim: Dimension to compute entropy over.
        eps: Small constant for numerical stability.

    Returns:
        Entropy of shape (...).
    '''
    probs = F.softmax(logits, dim=dim)
    log_probs = F.log_softmax(logits, dim=dim)

    # H = -sum(p * log(p))
    # Use probs * log_probs directly (log_softmax handles the log)
    entropy = -torch.sum(probs * log_probs, dim=dim)

    return entropy


def compute_info_gain(
    logits_before: torch.Tensor,
    logits_after: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-10
) -> torch.Tensor:
    '''
    Compute information gain from observing new tokens.

    Args:
        logits_before: Logits before observation, shape (batch, seq_len, vocab).
        logits_after: Logits after observation, shape (batch, seq_len, vocab).
        mask: Optional mask of positions to compute IG for, shape (batch, seq_len).
        eps: Small constant for numerical stability.

    Returns:
        Information gain of shape (batch,).
    '''
    entropy_before = compute_entropy(logits_before, dim=-1)
    entropy_after = compute_entropy(logits_after, dim=-1)

    # Information gain = reduction in entropy
    info_gain = entropy_before - entropy_after

    if mask is not None:
        # Only sum over masked positions
        info_gain = (info_gain * mask).sum(dim=-1) / (mask.sum(dim=-1) + eps)
    else:
        info_gain = info_gain.mean(dim=-1)

    return info_gain


# ============================================================================
# Model Utility Functions
# ============================================================================

def detach_model_for_policy_training(model: nn.Module) -> None:
    '''
    Freeze MDM model parameters for policy training.

    When training the order policy, we don't want to update the MDM.
    This function sets requires_grad=False for all MDM parameters.

    Args:
        model: The MDM model to freeze.
    '''
    for param in model.parameters():
        param.requires_grad = False


def restore_model_gradients(model: nn.Module) -> None:
    '''
    Restore gradient computation for MDM model.

    Call this after policy training to enable MDM fine-tuning.

    Args:
        model: The MDM model to unfreeze.
    '''
    for param in model.parameters():
        param.requires_grad = True


class ModelFreezeContext:
    '''
    Context manager for temporarily freezing a model.

    Usage:
        with ModelFreezeContext(mdm_model):
            # MDM is frozen here
            loss = compute_policy_loss(...)
        # MDM is unfrozen after the block
    '''

    def __init__(self, model: nn.Module):
        self.model = model
        self._original_states = {}

    def __enter__(self):
        # Save original requires_grad states
        for name, param in self.model.named_parameters():
            self._original_states[name] = param.requires_grad
            param.requires_grad = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Restore original states
        for name, param in self.model.named_parameters():
            if name in self._original_states:
                param.requires_grad = self._original_states[name]
        return False


# ============================================================================
# Information Gain Objective
# ============================================================================

class InformationGainObjective:
    '''
    Information Gain objective for training order policy.

    This objective measures how good an unmasking order is by computing
    the cumulative remaining entropy as positions are unmasked.
    Lower cumulative entropy = better order.

    The key insight is that a good order should:
    1. Unmask "informative" positions first
    2. Quickly reduce uncertainty about remaining positions
    3. Lead to accurate predictions for subsequent positions
    '''

    def __init__(
        self,
        mdm_model: nn.Module,
        mask_token_id: int = 1,
        pad_token_id: int = 0,
        eps: float = 1e-10
    ):
        '''
        Args:
            mdm_model: The MDM model for computing predictions.
            mask_token_id: Token ID for [MASK].
            pad_token_id: Token ID for [PAD].
            eps: Small constant for numerical stability.
        '''
        self.model = mdm_model
        self.mask_id = mask_token_id
        self.pad_id = pad_token_id
        self.eps = eps

    def compute_entropy(self, logits: torch.Tensor) -> torch.Tensor:
        '''
        Compute entropy of prediction distribution.

        Args:
            logits: Logits of shape (batch, seq_len, vocab) or (batch, vocab).

        Returns:
            Entropy of shape (batch, seq_len) or (batch,).
        '''
        return compute_entropy(logits, dim=-1, eps=self.eps)

    def compute_remaining_entropy(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        '''
        Compute total entropy over remaining masked positions.

        Args:
            input_ids: Input with some positions masked, shape (batch, seq_len).
            attention_mask: Attention mask, shape (batch, seq_len).

        Returns:
            Total remaining entropy, shape (batch,).
        '''
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)

        entropy = self.compute_entropy(logits)  # (batch, seq_len)

        # Only sum over masked positions
        is_masked = (input_ids == self.mask_id).float()
        remaining_entropy = (entropy * is_masked).sum(dim=-1)

        return remaining_entropy

    def compute_loss_for_order(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        order: torch.Tensor,
        prompt_length: int,
        return_trajectory: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
        '''
        Compute cumulative remaining entropy loss for a given unmasking order.

        This simulates unmasking positions in the specified order and
        accumulates the remaining entropy at each step.

        Args:
            input_ids: Input with answer region masked, shape (batch, seq_len).
            target_ids: Ground truth tokens, shape (batch, seq_len).
            order: Unmasking order for answer region, shape (answer_len,).
                   order[t] = relative position in answer region to unmask at step t.
            prompt_length: Length of prompt (positions before answer region).
            return_trajectory: If True, return step-by-step entropies.

        Returns:
            If return_trajectory=False: Cumulative entropy loss (batch,).
            If return_trajectory=True: (loss, {'step_entropies': [...], ...}).
        '''
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        answer_len = len(order)

        # Start with all answer positions masked
        current_ids = input_ids.clone()

        cumulative_entropy = torch.zeros(batch_size, device=device)
        step_entropies = []

        for step, rel_pos in enumerate(order):
            # Compute remaining entropy before this unmask step
            remaining_entropy = self.compute_remaining_entropy(current_ids)
            cumulative_entropy = cumulative_entropy + remaining_entropy
            step_entropies.append(remaining_entropy.mean().item())

            # Unmask this position (reveal the true token)
            abs_pos = prompt_length + rel_pos
            current_ids[:, abs_pos] = target_ids[:, abs_pos]

        # Normalize by number of steps
        loss = cumulative_entropy / answer_len

        if return_trajectory:
            return loss, {
                'step_entropies': step_entropies,
                'final_entropy': self.compute_remaining_entropy(current_ids).mean().item()
            }

        return loss

    def compute_contrastive_loss(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        learned_order: torch.Tensor,
        prompt_length: int,
        n_random_baselines: int = 3
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        '''
        Compute contrastive loss comparing learned order with baselines.

        The contrastive loss encourages the learned order to be better than:
        1. Left-to-right (L2R) order
        2. Random orders (averaged)

        Args:
            input_ids: Input with answer region masked, shape (batch, seq_len).
            target_ids: Ground truth tokens, shape (batch, seq_len).
            learned_order: Learned unmasking order, shape (answer_len,).
            prompt_length: Length of prompt.
            n_random_baselines: Number of random baseline orders to average.

        Returns:
            main_loss: Loss for the learned order.
            contrastive_loss: margin loss (learned should be better than baselines).
            metrics: Dictionary with loss values for logging.
        '''
        device = input_ids.device
        answer_len = len(learned_order)

        # Compute loss for learned order
        learned_loss = self.compute_loss_for_order(
            input_ids, target_ids, learned_order, prompt_length
        )

        # Compute loss for L2R baseline
        l2r_order = torch.arange(answer_len, device=device)
        l2r_loss = self.compute_loss_for_order(
            input_ids, target_ids, l2r_order, prompt_length
        )

        # Compute average loss for random baselines
        random_losses = []
        for _ in range(n_random_baselines):
            random_order = torch.randperm(answer_len, device=device)
            random_loss = self.compute_loss_for_order(
                input_ids, target_ids, random_order, prompt_length
            )
            random_losses.append(random_loss)

        random_loss_avg = torch.stack(random_losses).mean(dim=0)

        # Contrastive loss: learned should be better (lower) than baselines
        # Use margin-based loss: max(0, learned - baseline + margin)
        margin = 0.0  # We want learned < baseline, no margin needed
        contrastive_vs_l2r = F.relu(learned_loss - l2r_loss + margin)
        contrastive_vs_random = F.relu(learned_loss - random_loss_avg + margin)
        contrastive_loss = contrastive_vs_l2r + contrastive_vs_random

        metrics = {
            'learned_loss': learned_loss.mean().item(),
            'l2r_loss': l2r_loss.mean().item(),
            'random_loss': random_loss_avg.mean().item(),
            'contrastive_vs_l2r': contrastive_vs_l2r.mean().item(),
            'contrastive_vs_random': contrastive_vs_random.mean().item(),
            'improvement_vs_l2r': (l2r_loss - learned_loss).mean().item(),
            'improvement_vs_random': (random_loss_avg - learned_loss).mean().item(),
        }

        return learned_loss.mean(), contrastive_loss.mean(), metrics


# ============================================================================
# Prediction Accuracy Objective
# ============================================================================

class PredictionAccuracyObjective:
    '''
    Alternative objective based on prediction accuracy.

    A good unmasking order should lead to high prediction accuracy
    at each step. This is more directly related to the downstream task.
    '''

    def __init__(
        self,
        mdm_model: nn.Module,
        mask_token_id: int = 1,
        pad_token_id: int = 0
    ):
        '''
        Args:
            mdm_model: The MDM model.
            mask_token_id: Token ID for [MASK].
            pad_token_id: Token ID for [PAD].
        '''
        self.model = mdm_model
        self.mask_id = mask_token_id
        self.pad_id = pad_token_id

    def compute_loss_for_order(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        order: torch.Tensor,
        prompt_length: int,
        return_trajectory: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict]]:
        '''
        Compute cumulative cross-entropy loss for a given unmasking order.

        At each step, we predict the next position to unmask and compute
        the cross-entropy loss. Lower cumulative CE = better order.

        Args:
            input_ids: Input with answer region masked, shape (batch, seq_len).
            target_ids: Ground truth tokens, shape (batch, seq_len).
            order: Unmasking order for answer region, shape (answer_len,).
            prompt_length: Length of prompt.
            return_trajectory: If True, return step-by-step losses.

        Returns:
            If return_trajectory=False: Cumulative CE loss (batch,).
            If return_trajectory=True: (loss, {'step_losses': [...], ...}).
        '''
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        answer_len = len(order)

        current_ids = input_ids.clone()
        cumulative_loss = torch.zeros(batch_size, device=device)
        step_losses = []
        step_accuracies = []

        for step, rel_pos in enumerate(order):
            abs_pos = prompt_length + rel_pos

            # Get prediction for this position
            with torch.no_grad():
                logits = self.model(current_ids)

            # Cross-entropy loss at this position
            pos_logits = logits[:, abs_pos, :]  # (batch, vocab)
            pos_target = target_ids[:, abs_pos]  # (batch,)
            step_loss = F.cross_entropy(pos_logits, pos_target, reduction='none')
            cumulative_loss = cumulative_loss + step_loss

            # Track accuracy
            pred = pos_logits.argmax(dim=-1)
            acc = (pred == pos_target).float().mean().item()
            step_losses.append(step_loss.mean().item())
            step_accuracies.append(acc)

            # Unmask this position
            current_ids[:, abs_pos] = target_ids[:, abs_pos]

        # Normalize by number of steps
        loss = cumulative_loss / answer_len

        if return_trajectory:
            return loss, {
                'step_losses': step_losses,
                'step_accuracies': step_accuracies,
                'avg_accuracy': sum(step_accuracies) / len(step_accuracies)
            }

        return loss


# ============================================================================
# Combined Training Objective
# ============================================================================

def compute_total_loss(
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
    Compute total training loss for order policy.

    Combines multiple objectives:
    1. Main loss (information gain or prediction accuracy)
    2. Contrastive loss (learned order should beat baselines)
    3. Entropy regularization (encourage exploration)

    Args:
        mdm_model: The MDM model (will be frozen during this computation).
        order_policy: The order policy to train.
        input_ids: Input with answer region masked, shape (batch, seq_len).
        target_ids: Ground truth tokens, shape (batch, seq_len).
        prompt_length: Length of prompt.
        temperature: Gumbel-Softmax temperature for policy sampling.
        lambda_contrastive: Weight for contrastive loss.
        lambda_entropy: Weight for policy entropy regularization.
        n_random_baselines: Number of random baselines for contrastive loss.
        mask_token_id: Token ID for [MASK].
        objective_type: 'info_gain' or 'prediction_accuracy'.

    Returns:
        total_loss: Combined loss for backpropagation.
        order: The sampled unmasking order.
        metrics: Dictionary with individual loss components.
    '''
    device = input_ids.device

    # Sample order from policy
    order, policy_info = order_policy.get_order(temperature=temperature, hard=True)

    # Create objective
    if objective_type == 'info_gain':
        objective = InformationGainObjective(mdm_model, mask_token_id)
    else:
        objective = PredictionAccuracyObjective(mdm_model, mask_token_id)

    # Freeze MDM for policy training
    with ModelFreezeContext(mdm_model):
        # Main loss
        main_loss, contrastive_loss, obj_metrics = objective.compute_contrastive_loss(
            input_ids, target_ids, order, prompt_length, n_random_baselines
        )

    # Policy entropy regularization (encourage exploration)
    if hasattr(order_policy, 'entropy'):
        policy_entropy = order_policy.entropy()
    else:
        policy_entropy = torch.tensor(0.0, device=device)

    # Combine losses
    total_loss = (
        main_loss +
        lambda_contrastive * contrastive_loss -
        lambda_entropy * policy_entropy  # Maximize entropy = minimize negative entropy
    )

    # Collect metrics
    metrics = {
        'total_loss': total_loss.item(),
        'main_loss': main_loss.item(),
        'contrastive_loss': contrastive_loss.item(),
        'policy_entropy': policy_entropy.item() if isinstance(policy_entropy, torch.Tensor) else policy_entropy,
        'temperature': temperature,
        **obj_metrics
    }

    if 'swap_indices' in policy_info:
        metrics['swap_indices'] = policy_info['swap_indices']

    return total_loss, order, metrics


# ============================================================================
# Legacy Classes (backward compatibility)
# ============================================================================

class EntropyObjective:
    '''
    Simple entropy-based objective.

    Encourages unmasking positions with high entropy first.
    Kept for backward compatibility.
    '''

    def __init__(self):
        pass

    def compute_position_scores(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        mask_token_id: int = 1
    ) -> torch.Tensor:
        '''
        Compute entropy-based scores for each masked position.

        Args:
            model: The MDM model.
            input_ids: Input IDs with masks, shape (batch, seq_len).
            mask_token_id: Token ID for [MASK].

        Returns:
            Scores for each position, shape (batch, seq_len).
        '''
        with torch.no_grad():
            logits = model(input_ids)

        entropy = compute_entropy(logits, dim=-1)
        is_masked = (input_ids == mask_token_id).float()
        scores = entropy * is_masked

        scores = torch.where(
            input_ids == mask_token_id,
            scores,
            torch.tensor(-float('inf'), device=input_ids.device)
        )

        return scores


# ============================================================================
# Module Exports
# ============================================================================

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


# ============================================================================
# Tests
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Testing Information Gain Objective")
    print("=" * 60)

    # Try to use real SmallMDM, fallback to MockMDM
    try:
        from order_learning.models import SmallMDM, MDMConfig
        config = MDMConfig(vocab_size=20, hidden_dim=64, num_layers=2, num_heads=2)
        USE_REAL_MODEL = True
        print("Using real SmallMDM model")
    except ImportError:
        USE_REAL_MODEL = False
        print("Using MockMDM model (SmallMDM not available)")

    # Create a simple mock MDM model for testing (fallback)
    class MockMDM(nn.Module):
        def __init__(self, vocab_size=20, hidden_dim=64):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_dim)
            self.proj = nn.Linear(hidden_dim, vocab_size)

        def forward(self, input_ids, attention_mask=None):
            x = self.embed(input_ids)
            return self.proj(x)

    # Test entropy computation
    print("\n--- Testing compute_entropy ---")
    logits = torch.randn(4, 32, 20)
    entropy = compute_entropy(logits)
    print(f"  Logits shape: {logits.shape}")
    print(f"  Entropy shape: {entropy.shape}")
    print(f"  Entropy range: [{entropy.min().item():.4f}, {entropy.max().item():.4f}]")

    # Uniform distribution should have max entropy
    uniform_logits = torch.zeros(4, 32, 20)
    uniform_entropy = compute_entropy(uniform_logits)
    print(f"  Uniform entropy: {uniform_entropy[0, 0].item():.4f}")
    print(f"  Max possible entropy (log 20): {torch.log(torch.tensor(20.0)).item():.4f}")

    # Test info gain
    print("\n--- Testing compute_info_gain ---")
    logits_before = torch.randn(4, 32, 20)
    logits_after = logits_before.clone()
    logits_after[:, :, 0] += 5  # Make one class more likely
    info_gain = compute_info_gain(logits_before, logits_after)
    print(f"  Info gain shape: {info_gain.shape}")
    print(f"  Info gain values: {info_gain.tolist()}")

    # Test InformationGainObjective
    print("\n--- Testing InformationGainObjective ---")
    if USE_REAL_MODEL:
        model = SmallMDM(config=config)
    else:
        model = MockMDM()
    objective = InformationGainObjective(model, mask_token_id=1)

    batch_size = 2
    seq_len = 16
    prompt_len = 8
    answer_len = seq_len - prompt_len

    # Create test input
    input_ids = torch.randint(2, 20, (batch_size, seq_len))
    input_ids[:, prompt_len:] = 1  # Mask answer region
    target_ids = torch.randint(2, 20, (batch_size, seq_len))

    # Test compute_remaining_entropy
    remaining_entropy = objective.compute_remaining_entropy(input_ids)
    print(f"  Remaining entropy: {remaining_entropy.tolist()}")

    # Test compute_loss_for_order with L2R order
    l2r_order = torch.arange(answer_len)
    l2r_loss, l2r_info = objective.compute_loss_for_order(
        input_ids, target_ids, l2r_order, prompt_len, return_trajectory=True
    )
    print(f"  L2R loss: {l2r_loss.mean().item():.4f}")
    print(f"  L2R step entropies: {[f'{e:.2f}' for e in l2r_info['step_entropies']]}")

    # Test with random order
    random_order = torch.randperm(answer_len)
    random_loss, random_info = objective.compute_loss_for_order(
        input_ids, target_ids, random_order, prompt_len, return_trajectory=True
    )
    print(f"  Random loss: {random_loss.mean().item():.4f}")
    print(f"  Random order: {random_order.tolist()}")

    # Test contrastive loss
    print("\n--- Testing contrastive loss ---")
    learned_order = torch.randperm(answer_len)
    main_loss, contrastive_loss, metrics = objective.compute_contrastive_loss(
        input_ids, target_ids, learned_order, prompt_len, n_random_baselines=3
    )
    print(f"  Main loss: {main_loss.item():.4f}")
    print(f"  Contrastive loss: {contrastive_loss.item():.4f}")
    print(f"  Metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"    {k}: {v:.4f}")

    # Test PredictionAccuracyObjective
    print("\n--- Testing PredictionAccuracyObjective ---")
    pred_objective = PredictionAccuracyObjective(model, mask_token_id=1)
    pred_loss, pred_info = pred_objective.compute_loss_for_order(
        input_ids, target_ids, l2r_order, prompt_len, return_trajectory=True
    )
    print(f"  Prediction loss: {pred_loss.mean().item():.4f}")
    print(f"  Step accuracies: {[f'{a:.2f}' for a in pred_info['step_accuracies']]}")
    print(f"  Avg accuracy: {pred_info['avg_accuracy']:.4f}")

    # Test model freeze context
    print("\n--- Testing ModelFreezeContext ---")
    print(f"  Before freeze - param.requires_grad: {next(model.parameters()).requires_grad}")
    with ModelFreezeContext(model):
        print(f"  During freeze - param.requires_grad: {next(model.parameters()).requires_grad}")
    print(f"  After freeze - param.requires_grad: {next(model.parameters()).requires_grad}")

    # Test compute_total_loss with SingleSwapPolicy
    print("\n--- Testing compute_total_loss ---")
    try:
        from order_learning.models import SingleSwapPolicy

        policy = SingleSwapPolicy(seq_len=answer_len)

        total_loss, order, metrics = compute_total_loss(
            mdm_model=model,
            order_policy=policy,
            input_ids=input_ids,
            target_ids=target_ids,
            prompt_length=prompt_len,
            temperature=1.0,
            lambda_contrastive=0.1,
            lambda_entropy=0.01,
        )
        print(f"  Total loss: {total_loss.item():.4f}")
        print(f"  Order: {order.tolist()}")
        print(f"  Swap indices: {metrics.get('swap_indices', 'N/A')}")
        print(f"  Policy entropy: {metrics['policy_entropy']:.4f}")

        # Test gradient flow
        print("\n--- Testing gradient flow ---")
        policy.zero_grad()
        total_loss.backward()
        print(f"  swap_logits.grad exists: {policy.swap_logits.grad is not None}")
        if policy.swap_logits.grad is not None:
            print(f"  swap_logits.grad norm: {policy.swap_logits.grad.norm().item():.6f}")

    except ImportError as e:
        print(f"  Skipping compute_total_loss test: {e}")

    # Test different orders produce different losses
    print("\n--- Verifying order variance ---")
    losses = []
    for _ in range(10):
        random_order = torch.randperm(answer_len)
        loss = objective.compute_loss_for_order(
            input_ids, target_ids, random_order, prompt_len
        )
        losses.append(loss.mean().item())

    print(f"  Random order losses: min={min(losses):.4f}, max={max(losses):.4f}")
    print(f"  Variance: {torch.tensor(losses).var().item():.6f}")
    if USE_REAL_MODEL:
        # With real model, different orders should produce different losses
        assert max(losses) - min(losses) > 0.001, "Orders should produce different losses!"
        print("  Variance check passed (real model)")
    else:
        # MockMDM doesn't have position dependencies, so variance may be low
        print("  Skipping variance assertion (MockMDM has no position dependencies)")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

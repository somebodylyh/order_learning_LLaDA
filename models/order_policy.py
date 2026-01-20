'''
Order Policy Module for Learning Demasking Order

This module implements policies for learning optimal demasking orders in MDM.
The core innovation is learning WHICH positions to unmask in WHICH order,
rather than using a fixed left-to-right or random order.

Key Components:
- OrderPolicy: Abstract base class defining the interface
- SingleSwapPolicy: Learns a single swap on L2R base order (for validation)
- Temperature scheduling for Gumbel-Softmax annealing

Design Principles:
1. Start simple (single swap) to validate the concept
2. Framework supports extension to multi-swap and learned permutations
3. Gumbel-Softmax enables end-to-end gradient flow
'''

import math
from abc import ABC, abstractmethod
from typing import Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Utility Functions
# ============================================================================

def apply_swap_to_order(base_order: torch.Tensor, i: int, j: int) -> torch.Tensor:
    '''
    Apply a swap operation to a base order.

    Args:
        base_order: Base order tensor of shape (L,) or (batch, L).
        i: First position to swap.
        j: Second position to swap.

    Returns:
        New order with positions i and j swapped.
    '''
    order = base_order.clone()
    if order.dim() == 1:
        order[i], order[j] = order[j].clone(), order[i].clone()
    else:
        order[:, i], order[:, j] = order[:, j].clone(), order[:, i].clone()
    return order


def order_to_permutation_matrix(order: torch.Tensor) -> torch.Tensor:
    '''
    Convert an order vector to a permutation matrix.

    The order vector specifies the unmask sequence: order[t] = position to unmask at step t.
    The permutation matrix P is such that P[i, j] = 1 if position j is unmasked at step i.

    Args:
        order: Order tensor of shape (L,) containing position indices.

    Returns:
        Permutation matrix of shape (L, L).
    '''
    L = order.shape[-1]
    device = order.device
    P = torch.zeros(L, L, device=device)
    for t, pos in enumerate(order):
        P[t, pos] = 1.0
    return P


def swap_indices_to_pair(swap_idx: int, L: int) -> Tuple[int, int]:
    '''
    Convert a linear swap index to (i, j) pair.

    For L positions, there are L*(L-1)/2 possible swaps.
    We enumerate them as: (0,1), (0,2), ..., (0,L-1), (1,2), (1,3), ...

    Args:
        swap_idx: Linear index of the swap (0 to L*(L-1)/2 - 1).
        L: Sequence length.

    Returns:
        Tuple (i, j) where i < j.
    '''
    # Find i such that sum_{k=0}^{i-1} (L-1-k) <= swap_idx < sum_{k=0}^{i} (L-1-k)
    # sum_{k=0}^{i-1} (L-1-k) = i*(L-1) - i*(i-1)/2 = i*(2L-2-i+1)/2 = i*(2L-1-i)/2
    i = 0
    cumsum = 0
    while cumsum + (L - 1 - i) <= swap_idx:
        cumsum += (L - 1 - i)
        i += 1
    j = swap_idx - cumsum + i + 1
    return i, j


def pair_to_swap_index(i: int, j: int, L: int) -> int:
    '''
    Convert (i, j) pair to linear swap index.

    Args:
        i: First position (i < j).
        j: Second position.
        L: Sequence length.

    Returns:
        Linear swap index.
    '''
    if i > j:
        i, j = j, i
    # Number of swaps before row i: sum_{k=0}^{i-1} (L-1-k) = i*L - i - i*(i-1)/2
    offset = i * L - i - i * (i - 1) // 2
    return offset + (j - i - 1)


def get_all_swap_pairs(L: int) -> List[Tuple[int, int]]:
    '''
    Get all possible swap pairs for sequence length L.

    Args:
        L: Sequence length.

    Returns:
        List of (i, j) tuples where i < j.
    '''
    pairs = []
    for i in range(L):
        for j in range(i + 1, L):
            pairs.append((i, j))
    return pairs


# ============================================================================
# Temperature Scheduling
# ============================================================================

def get_temperature_schedule(
    epoch: int,
    total_epochs: int,
    t_start: float = 2.0,
    t_end: float = 0.1,
    schedule: Literal['exponential', 'linear', 'cosine'] = 'exponential'
) -> float:
    '''
    Compute temperature for Gumbel-Softmax annealing.

    Temperature starts high (soft sampling, better gradients) and decreases
    to low (hard sampling, closer to actual discrete behavior).

    Args:
        epoch: Current epoch (0-indexed).
        total_epochs: Total number of epochs.
        t_start: Starting temperature.
        t_end: Ending temperature.
        schedule: Annealing schedule type.

    Returns:
        Temperature value for current epoch.
    '''
    if total_epochs <= 1:
        return t_end

    progress = epoch / (total_epochs - 1)  # 0 to 1
    progress = min(max(progress, 0.0), 1.0)  # Clamp to [0, 1]

    if schedule == 'linear':
        return t_start + (t_end - t_start) * progress

    elif schedule == 'exponential':
        # t = t_start * (t_end / t_start)^progress
        log_t_start = math.log(t_start)
        log_t_end = math.log(t_end)
        return math.exp(log_t_start + (log_t_end - log_t_start) * progress)

    elif schedule == 'cosine':
        # Cosine annealing
        return t_end + (t_start - t_end) * (1 + math.cos(math.pi * progress)) / 2

    else:
        raise ValueError(f"Unknown schedule: {schedule}")


class TemperatureScheduler:
    '''
    Helper class to manage temperature scheduling during training.
    '''

    def __init__(
        self,
        t_start: float = 2.0,
        t_end: float = 0.1,
        total_epochs: int = 100,
        schedule: Literal['exponential', 'linear', 'cosine'] = 'exponential'
    ):
        self.t_start = t_start
        self.t_end = t_end
        self.total_epochs = total_epochs
        self.schedule = schedule
        self._current_epoch = 0

    @property
    def temperature(self) -> float:
        return get_temperature_schedule(
            self._current_epoch, self.total_epochs,
            self.t_start, self.t_end, self.schedule
        )

    def step(self):
        '''Advance to next epoch.'''
        self._current_epoch += 1

    def set_epoch(self, epoch: int):
        '''Set current epoch directly.'''
        self._current_epoch = epoch


# ============================================================================
# Abstract Base Class
# ============================================================================

class OrderPolicy(ABC, nn.Module):
    '''
    Abstract base class for order policies.

    An order policy determines the sequence in which masked positions
    should be unmasked. Different policies can implement different
    strategies (single swap, multi-swap, learned permutation, etc.).
    '''

    def __init__(self, seq_len: int):
        '''
        Args:
            seq_len: Length of the sequence to order.
        '''
        super().__init__()
        self.seq_len = seq_len

    @abstractmethod
    def get_order(
        self,
        temperature: float = 1.0,
        hard: bool = True
    ) -> Tuple[torch.Tensor, Dict]:
        '''
        Get the unmask order.

        Args:
            temperature: Gumbel-Softmax temperature (lower = harder).
            hard: If True, use straight-through estimator for hard samples.

        Returns:
            order: Tensor of shape (seq_len,) containing position indices.
                   order[t] = position to unmask at step t.
            info: Dictionary with additional information (e.g., probabilities).
        '''
        pass

    def get_base_order(self) -> torch.Tensor:
        '''
        Get the base L2R order.

        Returns:
            Tensor of shape (seq_len,) with values [0, 1, 2, ..., seq_len-1].
        '''
        return torch.arange(self.seq_len, device=self._get_device())

    def _get_device(self) -> torch.device:
        '''Get the device of model parameters.'''
        try:
            return next(self.parameters()).device
        except StopIteration:
            return torch.device('cpu')


# ============================================================================
# Single Swap Policy
# ============================================================================

class SingleSwapPolicy(OrderPolicy):
    '''
    Single Swap Policy for learning optimal unmask order.

    This policy learns a single swap operation on top of the L2R base order.
    The swap is parameterized by learnable logits over all L*(L-1)/2 possible
    swap pairs. Gumbel-Softmax is used for differentiable sampling.

    Parameter space: L*(L-1)/2 possible swaps
    Example for L=4: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) = 6 swaps

    Training uses Gumbel-Softmax with temperature annealing:
    - High temperature: soft selection, better gradient flow
    - Low temperature: hard selection, closer to discrete behavior
    '''

    def __init__(self, seq_len: int, init_scale: float = 0.01):
        '''
        Args:
            seq_len: Length of the sequence.
            init_scale: Scale for initializing swap logits.
        '''
        super().__init__(seq_len)

        # Number of possible swaps: L*(L-1)/2
        self.num_swaps = seq_len * (seq_len - 1) // 2

        # Learnable logits for each swap
        # Initialize near zero for uniform initial distribution
        self.swap_logits = nn.Parameter(
            torch.randn(self.num_swaps) * init_scale
        )

        # Cache swap pairs for efficiency
        self._swap_pairs = get_all_swap_pairs(seq_len)

    def get_swap_probs(self) -> torch.Tensor:
        '''
        Get the probability distribution over swaps.

        Returns:
            Tensor of shape (num_swaps,) summing to 1.
        '''
        return F.softmax(self.swap_logits, dim=0)

    def sample_swap(
        self,
        temperature: float = 1.0,
        hard: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        '''
        Sample a swap using Gumbel-Softmax.

        Args:
            temperature: Gumbel-Softmax temperature.
            hard: If True, use straight-through estimator.

        Returns:
            swap_onehot: One-hot tensor of shape (num_swaps,).
            probs: Probability distribution over swaps.
            swap_pair: Tuple (i, j) of the selected swap positions.
        '''
        probs = self.get_swap_probs()

        # Gumbel-Softmax sampling
        swap_onehot = F.gumbel_softmax(
            self.swap_logits,
            tau=temperature,
            hard=hard,
            dim=0
        )

        # Get the selected swap index
        swap_idx = swap_onehot.argmax().item()
        swap_pair = self._swap_pairs[swap_idx]

        return swap_onehot, probs, swap_pair

    def get_order(
        self,
        temperature: float = 1.0,
        hard: bool = True
    ) -> Tuple[torch.Tensor, Dict]:
        '''
        Get the unmask order after applying the learned swap.

        Args:
            temperature: Gumbel-Softmax temperature.
            hard: If True, use hard sampling with STE.

        Returns:
            order: Tensor of shape (seq_len,) with the unmask order.
            info: Dictionary containing:
                - swap_indices: (i, j) tuple of swap positions
                - swap_onehot: one-hot vector of selected swap
                - probs: probability distribution over all swaps
        '''
        swap_onehot, probs, swap_pair = self.sample_swap(temperature, hard)

        # Get base L2R order
        base_order = self.get_base_order()

        # Apply the swap
        i, j = swap_pair
        order = apply_swap_to_order(base_order, i, j)

        info = {
            'swap_indices': swap_pair,
            'swap_onehot': swap_onehot,
            'probs': probs,
            'swap_idx': pair_to_swap_index(i, j, self.seq_len)
        }

        return order, info

    def get_swap_distribution_matrix(self) -> torch.Tensor:
        '''
        Get a matrix visualization of swap preferences.

        Returns:
            Tensor of shape (seq_len, seq_len) where entry [i,j] (i<j)
            contains the probability of swapping positions i and j.
            The matrix is symmetric with zeros on diagonal.
        '''
        probs = self.get_swap_probs()
        L = self.seq_len
        matrix = torch.zeros(L, L, device=probs.device)

        for idx, (i, j) in enumerate(self._swap_pairs):
            matrix[i, j] = probs[idx]
            matrix[j, i] = probs[idx]  # Symmetric

        return matrix

    def get_most_likely_swap(self) -> Tuple[int, int]:
        '''
        Get the most likely swap without sampling.

        Returns:
            Tuple (i, j) of the most probable swap positions.
        '''
        probs = self.get_swap_probs()
        best_idx = probs.argmax().item()
        return self._swap_pairs[best_idx]

    def get_top_k_swaps(self, k: int = 5) -> List[Tuple[Tuple[int, int], float]]:
        '''
        Get the top-k most likely swaps with their probabilities.

        Args:
            k: Number of top swaps to return.

        Returns:
            List of ((i, j), probability) tuples.
        '''
        probs = self.get_swap_probs()
        k = min(k, self.num_swaps)
        top_probs, top_indices = probs.topk(k)

        result = []
        for idx, prob in zip(top_indices.tolist(), top_probs.tolist()):
            result.append((self._swap_pairs[idx], prob))

        return result

    def entropy(self) -> torch.Tensor:
        '''
        Compute entropy of the swap distribution.

        Higher entropy means more uncertainty in swap selection.

        Returns:
            Scalar tensor with entropy value.
        '''
        probs = self.get_swap_probs()
        log_probs = torch.log(probs + 1e-10)
        return -(probs * log_probs).sum()


# ============================================================================
# Placeholder Classes for Future Extensions
# ============================================================================

class MultiSwapPolicy(OrderPolicy):
    '''
    Placeholder for multi-swap policy.

    This would learn multiple swaps to apply sequentially,
    enabling more complex reorderings.
    '''

    def __init__(self, seq_len: int, num_swaps: int = 2):
        super().__init__(seq_len)
        self.num_swap_ops = num_swaps
        raise NotImplementedError("MultiSwapPolicy is not yet implemented")

    def get_order(
        self,
        temperature: float = 1.0,
        hard: bool = True
    ) -> Tuple[torch.Tensor, Dict]:
        raise NotImplementedError


class AdaptiveOrderPolicy(OrderPolicy):
    '''
    Placeholder for adaptive/autoregressive order policy.

    This would select the next position to unmask based on
    the current state of the sequence, rather than committing
    to a fixed order upfront.
    '''

    def __init__(self, seq_len: int, hidden_dim: int = 64):
        super().__init__(seq_len)
        self.hidden_dim = hidden_dim
        raise NotImplementedError("AdaptiveOrderPolicy is not yet implemented")

    def get_order(
        self,
        temperature: float = 1.0,
        hard: bool = True
    ) -> Tuple[torch.Tensor, Dict]:
        raise NotImplementedError

    def get_next_position(
        self,
        hidden_states: torch.Tensor,
        unmasked_positions: torch.Tensor,
        temperature: float = 1.0
    ) -> Tuple[int, Dict]:
        '''Select the next position to unmask given current state.'''
        raise NotImplementedError


class LearnedPermutationPolicy(OrderPolicy):
    '''
    Placeholder for learned permutation policy.

    This would directly learn a permutation matrix using
    techniques like Sinkhorn normalization or Hungarian algorithm
    relaxations.
    '''

    def __init__(self, seq_len: int, num_sinkhorn_iters: int = 10):
        super().__init__(seq_len)
        self.num_sinkhorn_iters = num_sinkhorn_iters
        raise NotImplementedError("LearnedPermutationPolicy is not yet implemented")

    def get_order(
        self,
        temperature: float = 1.0,
        hard: bool = True
    ) -> Tuple[torch.Tensor, Dict]:
        raise NotImplementedError


# ============================================================================
# Legacy Classes (kept for backward compatibility)
# ============================================================================

class PositionOrderPolicy(nn.Module):
    '''
    Legacy position-based order policy.

    This policy predicts scores for each position based on hidden states,
    then samples positions to unmask. Kept for backward compatibility.
    '''

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        temperature: float = 1.0,
        mask_token_id: int = 1,
        pad_token_id: int = 0
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id

        # Build MLP layers
        layers = []
        current_dim = input_dim

        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, 1))
        self.network = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        prompt_lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Compute position scores and probabilities.

        Args:
            hidden_states: Shape (batch, seq_len, hidden_dim).
            input_ids: Shape (batch, seq_len).
            prompt_lengths: Shape (batch,).

        Returns:
            logits: Shape (batch, seq_len).
            probs: Shape (batch, seq_len).
        '''
        b, l, _ = hidden_states.shape
        device = hidden_states.device

        scores = self.network(hidden_states).squeeze(-1)

        is_masked = (input_ids == self.mask_token_id)
        is_pad = (input_ids == self.pad_token_id)

        if prompt_lengths is not None:
            position_ids = torch.arange(l, device=device).unsqueeze(0).expand(b, l)
            is_prompt = position_ids < prompt_lengths.unsqueeze(1)
            valid_mask = is_masked & ~is_prompt & ~is_pad
        else:
            valid_mask = is_masked & ~is_pad

        masked_scores = torch.where(
            valid_mask,
            scores,
            torch.tensor(-float('inf'), device=device)
        )

        logits = masked_scores / self.temperature
        probs = F.softmax(logits, dim=-1)

        all_inf = (valid_mask.sum(dim=-1) == 0)
        if all_inf.any():
            probs[all_inf] = 0.0

        return logits, probs

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        prompt_lengths: Optional[torch.Tensor] = None,
        num_samples: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        '''Sample positions to unmask.'''
        logits, probs = self.forward(hidden_states, input_ids, prompt_lengths)

        if num_samples == 1:
            sampled = torch.multinomial(probs, 1)
            log_probs = torch.log(probs.gather(1, sampled) + 1e-10)
        else:
            sampled = torch.multinomial(probs, num_samples, replacement=False)
            log_probs = torch.log(probs.gather(1, sampled) + 1e-10)

        return sampled, log_probs


# ============================================================================
# Module Exports
# ============================================================================

__all__ = [
    # Core classes
    'OrderPolicy',
    'SingleSwapPolicy',
    # Future extensions (placeholders)
    'MultiSwapPolicy',
    'AdaptiveOrderPolicy',
    'LearnedPermutationPolicy',
    # Legacy
    'PositionOrderPolicy',
    # Temperature scheduling
    'get_temperature_schedule',
    'TemperatureScheduler',
    # Utility functions
    'apply_swap_to_order',
    'order_to_permutation_matrix',
    'swap_indices_to_pair',
    'pair_to_swap_index',
    'get_all_swap_pairs',
]


# ============================================================================
# Tests
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Testing SingleSwapPolicy")
    print("=" * 60)

    # Create policy for sequence length 8
    L = 8
    policy = SingleSwapPolicy(seq_len=L)

    print(f"\nSequence length: {L}")
    print(f"Number of possible swaps: {policy.num_swaps}")
    print(f"Swap pairs: {policy._swap_pairs[:10]}...")  # First 10

    # Test swap index conversion
    print("\n--- Testing swap index conversion ---")
    for idx in [0, 1, 5, 10, 20]:
        if idx < policy.num_swaps:
            i, j = swap_indices_to_pair(idx, L)
            back_idx = pair_to_swap_index(i, j, L)
            print(f"  idx={idx} -> ({i},{j}) -> idx={back_idx}")
            assert back_idx == idx, "Conversion mismatch!"

    # Test get_order at different temperatures
    print("\n--- Testing get_order at different temperatures ---")
    for temp in [2.0, 1.0, 0.5, 0.1]:
        order, info = policy.get_order(temperature=temp, hard=True)
        swap = info['swap_indices']
        print(f"  temp={temp:.1f}: order={order.tolist()}, swap={swap}")

    # Test probability distribution
    print("\n--- Swap probability distribution ---")
    probs = policy.get_swap_probs()
    print(f"  Probs shape: {probs.shape}")
    print(f"  Sum: {probs.sum().item():.6f}")
    print(f"  Max prob: {probs.max().item():.4f}")
    print(f"  Entropy: {policy.entropy().item():.4f}")

    # Test most likely swap
    print(f"\n--- Most likely swap ---")
    best_swap = policy.get_most_likely_swap()
    print(f"  Most likely: {best_swap}")

    # Test top-k swaps
    print(f"\n--- Top-5 swaps ---")
    for swap_pair, prob in policy.get_top_k_swaps(5):
        print(f"  {swap_pair}: {prob:.4f}")

    # Test swap distribution matrix
    print("\n--- Swap distribution matrix ---")
    matrix = policy.get_swap_distribution_matrix()
    print(f"  Shape: {matrix.shape}")
    print(f"  Matrix:\n{matrix.detach().numpy().round(3)}")

    # Test gradient flow
    print("\n--- Testing gradient flow ---")
    policy.zero_grad()
    order, info = policy.get_order(temperature=1.0, hard=True)
    # The gradient flows through swap_onehot, not through the order indices
    # Use swap_onehot for loss computation to test gradient flow
    swap_onehot = info['swap_onehot']
    loss = swap_onehot.sum()  # Dummy loss that involves the differentiable output
    loss.backward()
    print(f"  swap_logits.grad exists: {policy.swap_logits.grad is not None}")
    if policy.swap_logits.grad is not None:
        print(f"  swap_logits.grad norm: {policy.swap_logits.grad.norm().item():.6f}")

    # Test temperature scheduling
    print("\n" + "=" * 60)
    print("Testing Temperature Scheduling")
    print("=" * 60)

    total_epochs = 100
    print("\n--- Temperature values across epochs ---")
    for schedule in ['exponential', 'linear', 'cosine']:
        temps = [get_temperature_schedule(e, total_epochs, schedule=schedule)
                 for e in [0, 25, 50, 75, 99]]
        print(f"  {schedule:12s}: {[f'{t:.3f}' for t in temps]}")

    # Test TemperatureScheduler
    print("\n--- TemperatureScheduler ---")
    scheduler = TemperatureScheduler(t_start=2.0, t_end=0.1, total_epochs=10)
    temps = []
    for _ in range(10):
        temps.append(scheduler.temperature)
        scheduler.step()
    print(f"  Temperatures: {[f'{t:.3f}' for t in temps]}")

    # Test utility functions
    print("\n" + "=" * 60)
    print("Testing Utility Functions")
    print("=" * 60)

    # apply_swap_to_order
    print("\n--- apply_swap_to_order ---")
    base = torch.arange(5)
    swapped = apply_swap_to_order(base, 1, 3)
    print(f"  Base: {base.tolist()}")
    print(f"  Swapped (1,3): {swapped.tolist()}")

    # order_to_permutation_matrix
    print("\n--- order_to_permutation_matrix ---")
    order = torch.tensor([2, 0, 3, 1])
    P = order_to_permutation_matrix(order)
    print(f"  Order: {order.tolist()}")
    print(f"  Permutation matrix:\n{P.int().numpy()}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

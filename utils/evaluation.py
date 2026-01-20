'''
Evaluation Utilities for Order Learning

This module provides comprehensive evaluation tools to analyze whether
the Order Policy has learned meaningful unmasking orders.

Key Features:
- Compare learned order with baselines (L2R, R2L, Random, Oracle)
- Compute various metrics (info gain, accuracy, sequence accuracy)
- Interpret what the learned order means semantically
- Stability analysis across multiple runs
'''

import itertools
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class OrderEvaluator:
    '''
    Comprehensive evaluator for Order Policy.

    Compares the learned order against multiple baselines and
    provides interpretable analysis of what was learned.
    '''

    def __init__(
        self,
        mdm_model: nn.Module,
        order_policy: nn.Module,
        test_loader: DataLoader,
        vocab: Any,
        mask_token_id: int = 1,
        pad_token_id: int = 0,
        device: str = 'cpu'
    ):
        '''
        Args:
            mdm_model: Trained MDM model.
            order_policy: Trained order policy.
            test_loader: Test data loader.
            vocab: Vocabulary object with encode/decode methods.
            mask_token_id: Token ID for [MASK].
            pad_token_id: Token ID for [PAD].
            device: Device to run evaluation on.
        '''
        self.mdm = mdm_model
        self.policy = order_policy
        self.test_loader = test_loader
        self.vocab = vocab
        self.mask_id = mask_token_id
        self.pad_id = pad_token_id
        self.device = torch.device(device)

        self.mdm.to(self.device)
        self.policy.to(self.device)
        self.mdm.eval()
        self.policy.eval()

    def evaluate_all(self) -> Dict[str, Any]:
        '''
        Run all evaluation metrics.

        Returns:
            Dictionary containing all evaluation results.
        '''
        results = {}

        # Compare different orders
        results['order_comparison'] = self.compare_orders()

        # Interpret learned order
        results['interpretation'] = self.interpret_learned_order()

        # Stability analysis
        results['stability'] = self.stability_analysis(n_runs=10)

        # Generation accuracy
        results['generation'] = self.evaluate_generation()

        return results

    def compare_orders(
        self,
        n_random_samples: int = 5,
        compute_oracle: bool = False
    ) -> Dict[str, Any]:
        '''
        Compare the learned order against various baselines.

        Order types:
        1. Learned: Order from trained policy
        2. L2R: Left-to-right order
        3. R2L: Right-to-left order
        4. Random: Average of multiple random orders
        5. Oracle: Exhaustive search for best order (only for small seq_len)

        Args:
            n_random_samples: Number of random orders to average.
            compute_oracle: Whether to compute oracle (expensive).

        Returns:
            Dictionary with comparison results.
        '''
        results = {
            'learned': {'info_gain_loss': [], 'step_accuracies': []},
            'l2r': {'info_gain_loss': [], 'step_accuracies': []},
            'r2l': {'info_gain_loss': [], 'step_accuracies': []},
            'random': {'info_gain_loss': [], 'step_accuracies': []},
        }

        if compute_oracle:
            results['oracle'] = {'info_gain_loss': [], 'step_accuracies': []}

        with torch.no_grad():
            for batch in self.test_loader:
                input_ids = batch['input_ids'].to(self.device)
                prompt_lengths = batch['prompt_length'].to(self.device)
                answer_lengths = batch['answer_length'].to(self.device)

                # Get first sample's answer length for orders
                answer_len = answer_lengths[0].item()
                prompt_len = prompt_lengths[0].item()

                # Prepare masked input
                masked_input = input_ids.clone()
                for i in range(input_ids.shape[0]):
                    start = prompt_lengths[i].item()
                    end = start + answer_lengths[i].item()
                    masked_input[i, start:end] = self.mask_id

                # Get learned order
                learned_order, _ = self.policy.get_order(temperature=0.1, hard=True)

                # Define orders
                l2r_order = torch.arange(answer_len, device=self.device)
                r2l_order = torch.arange(answer_len - 1, -1, -1, device=self.device)

                # Evaluate each order
                for order_name, order in [
                    ('learned', learned_order),
                    ('l2r', l2r_order),
                    ('r2l', r2l_order),
                ]:
                    loss, step_acc = self._evaluate_order(
                        masked_input, input_ids, order, prompt_len
                    )
                    results[order_name]['info_gain_loss'].append(loss)
                    results[order_name]['step_accuracies'].append(step_acc)

                # Random orders (average)
                random_losses = []
                random_accs = []
                for _ in range(n_random_samples):
                    random_order = torch.randperm(answer_len, device=self.device)
                    loss, step_acc = self._evaluate_order(
                        masked_input, input_ids, random_order, prompt_len
                    )
                    random_losses.append(loss)
                    random_accs.append(step_acc)

                results['random']['info_gain_loss'].append(sum(random_losses) / len(random_losses))
                avg_random_acc = [sum(accs) / len(accs) for accs in zip(*random_accs)]
                results['random']['step_accuracies'].append(avg_random_acc)

                # Oracle (exhaustive search) - only for small answer_len
                if compute_oracle and answer_len <= 6:
                    best_loss = float('inf')
                    best_order = None
                    best_acc = None

                    for perm in itertools.permutations(range(answer_len)):
                        order = torch.tensor(perm, device=self.device)
                        loss, step_acc = self._evaluate_order(
                            masked_input, input_ids, order, prompt_len
                        )
                        if loss < best_loss:
                            best_loss = loss
                            best_order = perm
                            best_acc = step_acc

                    results['oracle']['info_gain_loss'].append(best_loss)
                    results['oracle']['step_accuracies'].append(best_acc)

        # Aggregate results
        summary = {}
        for order_name, data in results.items():
            if data['info_gain_loss']:
                summary[order_name] = {
                    'mean_loss': sum(data['info_gain_loss']) / len(data['info_gain_loss']),
                    'mean_step_acc': [
                        sum(accs) / len(accs)
                        for accs in zip(*data['step_accuracies'])
                    ] if data['step_accuracies'] else [],
                }

        # Compute relative improvements
        if 'learned' in summary and 'l2r' in summary:
            l2r_loss = summary['l2r']['mean_loss']
            learned_loss = summary['learned']['mean_loss']
            summary['improvement_vs_l2r'] = (l2r_loss - learned_loss) / l2r_loss * 100

        if 'learned' in summary and 'random' in summary:
            random_loss = summary['random']['mean_loss']
            learned_loss = summary['learned']['mean_loss']
            summary['improvement_vs_random'] = (random_loss - learned_loss) / random_loss * 100

        return summary

    def _evaluate_order(
        self,
        masked_input: torch.Tensor,
        target_ids: torch.Tensor,
        order: torch.Tensor,
        prompt_length: int
    ) -> Tuple[float, List[float]]:
        '''
        Evaluate a specific order on a batch.

        Returns:
            Tuple of (cumulative_entropy_loss, step_accuracies).
        '''
        batch_size = masked_input.shape[0]
        answer_len = len(order)

        current_ids = masked_input.clone()
        cumulative_entropy = 0.0
        step_accuracies = []

        for step, rel_pos in enumerate(order):
            abs_pos = prompt_length + rel_pos.item()

            # Get predictions
            logits = self.mdm(current_ids)

            # Compute entropy at masked positions
            is_masked = (current_ids == self.mask_id).float()
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            entropy = -(probs * log_probs).sum(dim=-1)
            remaining_entropy = (entropy * is_masked).sum(dim=-1).mean().item()
            cumulative_entropy += remaining_entropy

            # Compute accuracy at this position
            pred = logits[:, abs_pos, :].argmax(dim=-1)
            target = target_ids[:, abs_pos]
            acc = (pred == target).float().mean().item()
            step_accuracies.append(acc)

            # Unmask position
            current_ids[:, abs_pos] = target_ids[:, abs_pos]

        return cumulative_entropy / answer_len, step_accuracies

    def interpret_learned_order(self) -> Dict[str, Any]:
        '''
        Interpret what the learned order means semantically.

        For arithmetic tasks, analyzes which digit positions are
        prioritized and what that might indicate.

        Returns:
            Dictionary with interpretation results.
        '''
        with torch.no_grad():
            # Get learned order
            order, info = self.policy.get_order(temperature=0.1, hard=True)
            order_list = order.tolist()

            # Get swap info if available
            swap = info.get('swap_indices', None)

            # Get probability distribution
            if hasattr(self.policy, 'get_swap_probs'):
                probs = self.policy.get_swap_probs()
                top_swaps = self.policy.get_top_k_swaps(5)
                entropy = self.policy.entropy().item()
            else:
                probs = None
                top_swaps = []
                entropy = 0.0

        interpretation = {
            'learned_order': order_list,
            'swap_applied': swap,
            'top_swaps': top_swaps,
            'distribution_entropy': entropy,
        }

        # Semantic interpretation for arithmetic
        answer_len = len(order_list)
        if answer_len <= 4:
            # Interpret digit positions
            position_names = ['ones', 'tens', 'hundreds', 'thousands'][:answer_len]
            interpretation['position_semantics'] = {
                i: position_names[i] for i in range(answer_len)
            }

            # Analyze which positions are moved earlier/later
            l2r_order = list(range(answer_len))
            early_positions = [order_list.index(i) for i in range(answer_len)]

            interpretation['position_priority'] = {
                position_names[i]: early_positions[i]
                for i in range(answer_len)
            }

            # Generate natural language interpretation
            if swap:
                i, j = swap
                interpretation['description'] = (
                    f"The policy swaps positions {i} ({position_names[i]}) and {j} ({position_names[j]}). "
                    f"This means the {position_names[j]} digit is generated before the {position_names[i]} digit."
                )

        return interpretation

    def stability_analysis(self, n_runs: int = 10) -> Dict[str, Any]:
        '''
        Analyze stability of learned order across multiple samples.

        Args:
            n_runs: Number of sampling runs.

        Returns:
            Dictionary with stability metrics.
        '''
        orders = []
        swaps = []

        with torch.no_grad():
            for _ in range(n_runs):
                order, info = self.policy.get_order(temperature=1.0, hard=True)
                orders.append(order.tolist())
                if 'swap_indices' in info:
                    swaps.append(info['swap_indices'])

        # Analyze order consistency
        unique_orders = len(set(tuple(o) for o in orders))
        most_common_order = max(set(tuple(o) for o in orders),
                                key=lambda x: orders.count(list(x)))

        # Analyze swap consistency
        if swaps:
            unique_swaps = len(set(swaps))
            most_common_swap = max(set(swaps), key=swaps.count)
            swap_consistency = swaps.count(most_common_swap) / len(swaps)
        else:
            unique_swaps = 0
            most_common_swap = None
            swap_consistency = 0.0

        return {
            'n_runs': n_runs,
            'unique_orders': unique_orders,
            'order_consistency': orders.count(list(most_common_order)) / n_runs,
            'most_common_order': list(most_common_order),
            'unique_swaps': unique_swaps,
            'most_common_swap': most_common_swap,
            'swap_consistency': swap_consistency,
        }

    @torch.no_grad()
    def evaluate_generation(
        self,
        num_samples: int = 100,
        num_steps: int = None
    ) -> Dict[str, float]:
        '''
        Evaluate generation accuracy on test set.

        Args:
            num_samples: Maximum number of samples to evaluate.
            num_steps: Number of generation steps (None = answer_len).

        Returns:
            Dictionary with generation metrics.
        '''
        correct_tokens = 0
        total_tokens = 0
        correct_sequences = 0
        total_sequences = 0

        for batch_idx, batch in enumerate(self.test_loader):
            if total_sequences >= num_samples:
                break

            input_ids = batch['input_ids'].to(self.device)
            prompt_lengths = batch['prompt_length'].to(self.device)
            answer_lengths = batch['answer_length'].to(self.device)

            b = input_ids.shape[0]

            for i in range(b):
                if total_sequences >= num_samples:
                    break

                prompt = input_ids[i:i+1, :prompt_lengths[i]]
                gen_len = answer_lengths[i].item()
                steps = num_steps or max(1, gen_len // 2)

                generated = self.mdm.generate(prompt, gen_length=gen_len, num_steps=steps)

                pred = generated[0, prompt_lengths[i]:prompt_lengths[i] + gen_len]
                true = input_ids[i, prompt_lengths[i]:prompt_lengths[i] + gen_len]

                matches = (pred == true)
                correct_tokens += matches.sum().item()
                total_tokens += gen_len

                if matches.all():
                    correct_sequences += 1
                total_sequences += 1

        return {
            'token_accuracy': correct_tokens / max(1, total_tokens),
            'sequence_accuracy': correct_sequences / max(1, total_sequences),
            'total_samples': total_sequences,
        }


def evaluate_order_strategies(
    mdm_model: nn.Module,
    test_loader: DataLoader,
    answer_len: int,
    prompt_len: int,
    mask_token_id: int = 1,
    device: str = 'cpu'
) -> Dict[str, Dict[str, float]]:
    '''
    Quick evaluation of different order strategies without a trained policy.

    Useful for baseline comparisons.

    Args:
        mdm_model: MDM model.
        test_loader: Test data loader.
        answer_len: Length of answer region.
        prompt_len: Length of prompt.
        mask_token_id: Mask token ID.
        device: Device.

    Returns:
        Dictionary mapping strategy names to metrics.
    '''
    device = torch.device(device)
    mdm_model.to(device)
    mdm_model.eval()

    strategies = {
        'l2r': torch.arange(answer_len, device=device),
        'r2l': torch.arange(answer_len - 1, -1, -1, device=device),
        'middle_out': _create_middle_out_order(answer_len, device),
    }

    results = {name: {'losses': [], 'accuracies': []} for name in strategies}

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            prompt_lengths = batch['prompt_length'].to(device)

            # Prepare masked input
            masked_input = input_ids.clone()
            for i in range(input_ids.shape[0]):
                start = prompt_lengths[i].item()
                end = start + answer_len
                masked_input[i, start:end] = mask_token_id

            for name, order in strategies.items():
                loss, acc = _evaluate_single_order(
                    mdm_model, masked_input, input_ids, order,
                    prompt_len, mask_token_id
                )
                results[name]['losses'].append(loss)
                results[name]['accuracies'].append(acc)

    # Aggregate
    summary = {}
    for name, data in results.items():
        summary[name] = {
            'mean_loss': sum(data['losses']) / len(data['losses']),
            'mean_accuracy': sum(data['accuracies']) / len(data['accuracies']),
        }

    return summary


def _create_middle_out_order(length: int, device) -> torch.Tensor:
    '''Create middle-out order: start from middle, alternate left/right.'''
    order = []
    mid = length // 2
    left = mid - 1
    right = mid

    while len(order) < length:
        if right < length:
            order.append(right)
            right += 1
        if left >= 0 and len(order) < length:
            order.append(left)
            left -= 1

    return torch.tensor(order, device=device)


def _evaluate_single_order(
    model: nn.Module,
    masked_input: torch.Tensor,
    target_ids: torch.Tensor,
    order: torch.Tensor,
    prompt_length: int,
    mask_token_id: int
) -> Tuple[float, float]:
    '''Evaluate a single order on a batch.'''
    batch_size = masked_input.shape[0]
    answer_len = len(order)

    current_ids = masked_input.clone()
    cumulative_entropy = 0.0
    correct = 0
    total = 0

    for rel_pos in order:
        abs_pos = prompt_length + rel_pos.item()

        logits = model(current_ids)

        # Entropy
        is_masked = (current_ids == mask_token_id).float()
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1)
        cumulative_entropy += (entropy * is_masked).sum(dim=-1).mean().item()

        # Accuracy
        pred = logits[:, abs_pos, :].argmax(dim=-1)
        target = target_ids[:, abs_pos]
        correct += (pred == target).sum().item()
        total += batch_size

        # Unmask
        current_ids[:, abs_pos] = target_ids[:, abs_pos]

    return cumulative_entropy / answer_len, correct / total


# ============================================================================
# Module Exports
# ============================================================================

__all__ = [
    'OrderEvaluator',
    'evaluate_order_strategies',
]


# ============================================================================
# Tests
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Testing Evaluation Module")
    print("=" * 60)

    # Create mock components
    import sys
    sys.path.insert(0, '/Users/lyuyuhuan/LLaDA-1')

    from order_learning.data import ArithmeticDataset, VOCAB
    from order_learning.models import SmallMDM, MDMConfig, SingleSwapPolicy

    # Create small model and data
    config = MDMConfig(vocab_size=20, hidden_dim=64, num_layers=2, num_heads=2)
    model = SmallMDM(config=config)

    dataset = ArithmeticDataset(n_samples=50, max_val=99, seed=42)
    loader = DataLoader(dataset, batch_size=8)

    # Get answer length
    sample = dataset[0]
    answer_len = sample['answer_length'].item()
    prompt_len = sample['prompt_length'].item()

    # Create policy
    policy = SingleSwapPolicy(seq_len=answer_len)

    print(f"\nAnswer length: {answer_len}")
    print(f"Prompt length: {prompt_len}")

    # Test evaluate_order_strategies (no policy needed)
    print("\n--- Testing evaluate_order_strategies ---")
    strategy_results = evaluate_order_strategies(
        model, loader, answer_len, prompt_len
    )
    for name, metrics in strategy_results.items():
        print(f"  {name}: loss={metrics['mean_loss']:.4f}, acc={metrics['mean_accuracy']:.4f}")

    # Test OrderEvaluator
    print("\n--- Testing OrderEvaluator ---")
    evaluator = OrderEvaluator(
        mdm_model=model,
        order_policy=policy,
        test_loader=loader,
        vocab=VOCAB,
        mask_token_id=1,
        pad_token_id=0,
    )

    # Test compare_orders
    print("\n  Comparing orders...")
    comparison = evaluator.compare_orders(n_random_samples=3, compute_oracle=False)
    for order_name in ['learned', 'l2r', 'r2l', 'random']:
        if order_name in comparison:
            loss = comparison[order_name]['mean_loss']
            print(f"    {order_name}: loss={loss:.4f}")

    if 'improvement_vs_l2r' in comparison:
        print(f"    Improvement vs L2R: {comparison['improvement_vs_l2r']:.2f}%")

    # Test interpret_learned_order
    print("\n  Interpreting learned order...")
    interpretation = evaluator.interpret_learned_order()
    print(f"    Learned order: {interpretation['learned_order']}")
    print(f"    Swap applied: {interpretation['swap_applied']}")
    if 'description' in interpretation:
        print(f"    Description: {interpretation['description']}")

    # Test stability_analysis
    print("\n  Stability analysis...")
    stability = evaluator.stability_analysis(n_runs=5)
    print(f"    Order consistency: {stability['order_consistency']:.2f}")
    print(f"    Most common swap: {stability['most_common_swap']}")

    # Test evaluate_generation
    print("\n  Generation evaluation...")
    gen_results = evaluator.evaluate_generation(num_samples=20)
    print(f"    Token accuracy: {gen_results['token_accuracy']:.4f}")
    print(f"    Sequence accuracy: {gen_results['sequence_accuracy']:.4f}")

    print("\n" + "=" * 60)
    print("All evaluation tests passed!")
    print("=" * 60)

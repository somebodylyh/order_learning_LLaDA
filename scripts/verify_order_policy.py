"""Verify SingleSwapPolicy correctness.

Covers:
1) Swap space size and mapping coverage
2) Order output correctness after a known swap
3) Gumbel-Softmax hard sampling + gradient flow to swap_logits
"""

import os
import sys

import torch

# Ensure repo root is on sys.path so `order_learning` can be imported
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from order_learning.models.order_policy import (
    SingleSwapPolicy,
    apply_swap_to_order,
    get_all_swap_pairs,
    pair_to_swap_index,
    swap_indices_to_pair,
)


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_swap_space(seq_len: int) -> None:
    expected_num_swaps = seq_len * (seq_len - 1) // 2
    policy = SingleSwapPolicy(seq_len=seq_len)

    assert_true(
        policy.num_swaps == expected_num_swaps,
        f"num_swaps 错误: {policy.num_swaps} != {expected_num_swaps}",
    )
    assert_true(
        policy.swap_logits.shape == (expected_num_swaps,),
        f"swap_logits 维度错误: {policy.swap_logits.shape}",
    )

    pairs = get_all_swap_pairs(seq_len)
    assert_true(
        len(pairs) == expected_num_swaps,
        f"swap pairs 数量错误: {len(pairs)} != {expected_num_swaps}",
    )

    seen = set()
    for i, j in pairs:
        assert_true(i < j, f"swap pair 违反 i<j: {(i, j)}")
        seen.add((i, j))

    assert_true(
        len(seen) == expected_num_swaps,
        "swap pairs 存在重复",
    )

    # 验证 idx<->pair 的双向映射
    for idx in range(expected_num_swaps):
        i, j = swap_indices_to_pair(idx, seq_len)
        back_idx = pair_to_swap_index(i, j, seq_len)
        assert_true(
            back_idx == idx,
            f"swap index 映射不一致: idx={idx} -> ({i},{j}) -> {back_idx}",
        )

    print(f"[OK] swap space 验证通过 (L={seq_len}, num_swaps={expected_num_swaps})")


def check_order_swap(seq_len: int, i: int, j: int) -> None:
    policy = SingleSwapPolicy(seq_len=seq_len)

    # 强制选中指定 swap（设置极端 logits，确保选中）
    target_idx = pair_to_swap_index(i, j, seq_len)
    forced_logits = torch.full((policy.num_swaps,), -1e9)
    forced_logits[target_idx] = 1e9
    policy.swap_logits.data.copy_(forced_logits)

    order, info = policy.get_order(temperature=1.0, hard=True)
    expected = apply_swap_to_order(torch.arange(seq_len), i, j)

    assert_true(
        torch.equal(order.cpu(), expected.cpu()),
        f"order 交换结果错误: got={order.tolist()} expected={expected.tolist()}",
    )
    assert_true(
        info["swap_indices"] == (i, j),
        f"swap_indices 错误: got={info['swap_indices']} expected={(i, j)}",
    )

    print(f"[OK] order 交换验证通过 (swap={i,j})")


def check_gumbel_softmax_gradient(seq_len: int) -> None:
    policy = SingleSwapPolicy(seq_len=seq_len)
    policy.zero_grad()

    # 使用固定随机种子保证可复现
    torch.manual_seed(42)

    swap_onehot, _, _ = policy.sample_swap(temperature=1.0, hard=True)

    # 通过 onehot 构造可微损失，检查梯度回传
    weights = torch.arange(policy.num_swaps, dtype=swap_onehot.dtype)
    loss = (swap_onehot * weights).sum()
    loss.backward()

    grad = policy.swap_logits.grad
    assert_true(grad is not None, "swap_logits.grad 为 None，梯度未回传")
    assert_true(grad.abs().sum().item() > 0, "swap_logits.grad 全零，梯度异常")

    # 验证 hard=True 的 onehot 性质
    assert_true(
        torch.all((swap_onehot == 0) | (swap_onehot == 1)),
        "hard=True 时 swap_onehot 不是 one-hot",
    )
    assert_true(
        swap_onehot.sum().item() == 1.0,
        f"hard=True 时 onehot sum != 1: {swap_onehot.sum().item()}",
    )

    print("[OK] Gumbel-Softmax hard & 梯度回传验证通过")


def main() -> None:
    print("=" * 60)
    print("验证 SingleSwapPolicy 实现")
    print("=" * 60)

    L = 5
    check_swap_space(L)
    check_order_swap(seq_len=L, i=1, j=3)
    check_gumbel_softmax_gradient(seq_len=L)

    print("=" * 60)
    print("全部验证通过")
    print("=" * 60)


if __name__ == "__main__":
    main()

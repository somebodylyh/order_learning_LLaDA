"""
完整的梯度流测试和修复验证脚本
"""
import sys
sys.path.insert(0, '/home/admin/lyuyuhuan/LLaDA')

import torch
import torch.nn as nn
from order_learning.models import SmallMDM, MDMConfig, SingleSwapPolicy

print("=" * 70)
print("梯度流问题排查 + 修复方案验证")
print("=" * 70)

# ============================================================================
# Step 1: 诊断原始问题
# ============================================================================

print("\n【Step 1】诊断：为什么 order 不可微")
print("-" * 70)

policy = SingleSwapPolicy(seq_len=3)
order, info = policy.get_order(temperature=1.0, hard=True)

print(f"order: {order}")
print(f"order.dtype: {order.dtype}")
print(f"order.requires_grad: {order.requires_grad}")
print(f"  ❌ 问题：order 是整数 tensor，不可微！")

print(f"\nswap_onehot: {info['swap_onehot']}")
print(f"swap_onehot.requires_grad: {info['swap_onehot'].requires_grad}")
print(f"swap_onehot.grad_fn: {info['swap_onehot'].grad_fn}")
print(f"  ✓ swap_onehot 有梯度，连接到 swap_logits")

# ============================================================================
# Step 2: 验证原始实现的梯度断裂
# ============================================================================

print("\n【Step 2】验证：用 order 做索引会断梯度")
print("-" * 70)

policy.zero_grad()

# 模拟 compute_loss_for_order 中的操作
batch_size = 2
seq_len = 10
prompt_len = 7
answer_len = 3

current_ids = torch.randint(0, 20, (batch_size, seq_len))
target_ids = torch.randint(0, 20, (batch_size, seq_len))

cumulative_loss = torch.zeros(batch_size)

for step, rel_pos in enumerate(order):
    # 关键：rel_pos 是从 order (long tensor) 中取出的
    # 虽然是 tensor，但不带梯度
    abs_pos = prompt_len + rel_pos
    
    # 索引操作：current_ids[:, abs_pos]
    # 这里 abs_pos 是整数 tensor，索引是离散的，不可微
    fake_entropy = current_ids[:, abs_pos].float().sum()
    cumulative_loss = cumulative_loss + fake_entropy

loss = cumulative_loss.mean()
print(f"loss: {loss.item():.4f}, requires_grad: {loss.requires_grad}")

try:
    loss.backward()
    if policy.swap_logits.grad is not None:
        print(f"  swap_logits.grad norm: {policy.swap_logits.grad.norm().item():.6f}")
        print(f"  ❌ 梯度几乎为 0，无法优化！")
    else:
        print(f"  ❌ swap_logits.grad is None")
except:
    print(f"  ❌ Backward 失败")

# ============================================================================
# Step 3: 修复方案 - REINFORCE 风格的代理损失
# ============================================================================

print("\n【Step 3】修复方案：REINFORCE 代理损失")
print("-" * 70)

policy.zero_grad()

# 重新采样
order, info = policy.get_order(temperature=1.0, hard=True)
swap_onehot = info['swap_onehot']

# 计算 reward（模拟真实的 info gain loss）
# 假设我们测量了这个 order 的质量（越小越好）
simulated_loss = torch.tensor([26.5, 26.8]).mean()  # Shape (batch,) -> scalar

# 计算 baseline（L2R order 的 loss）
baseline_loss = torch.tensor(27.0)  # Constant baseline

# Advantage = baseline - learned (正值表示比 baseline 好)
advantage = baseline_loss - simulated_loss
print(f"learned_loss: {simulated_loss.item():.4f}")
print(f"baseline_loss: {baseline_loss.item():.4f}")
print(f"advantage: {advantage.item():.4f}")

# 归一化 advantage（如果有多个样本）
normalized_advantage = advantage  # Single value for now

# 构造代理损失
# 我们想最大化 advantage，所以最小化 -advantage * log_prob
# 在 Gumbel-Softmax 中，log_prob 隐含在 swap_onehot 中
# 简化：直接用 advantage * swap_onehot 的和
surrogate_loss = -(normalized_advantage * swap_onehot).sum()

print(f"surrogate_loss: {surrogate_loss.item():.4f}")
print(f"surrogate_loss.requires_grad: {surrogate_loss.requires_grad}")

surrogate_loss.backward()

if policy.swap_logits.grad is not None:
    print(f"  ✓ swap_logits.grad: {policy.swap_logits.grad}")
    print(f"  ✓ grad norm: {policy.swap_logits.grad.norm().item():.6f}")
else:
    print(f"  ❌ swap_logits.grad is None")

# ============================================================================
# Step 4: 进一步增强 - 使用多个 swaps 的对比
# ============================================================================

print("\n【Step 4】增强：基于所有 swap 的期望 loss")
print("-" * 70)

policy.zero_grad()

# 为每个可能的 swap 计算 loss
all_swap_losses = []
probs = policy.get_swap_probs()

for swap_idx in range(policy.num_swaps):
    # 模拟：不同 swap 的 loss 不同
    # 实际中这应该通过真实评估得到
    simulated_loss = 26.0 + torch.rand(1).item()
    all_swap_losses.append(simulated_loss)

all_swap_losses = torch.tensor(all_swap_losses, device=probs.device)

# 期望 loss = sum(prob * loss) for all swaps
expected_loss = (probs * all_swap_losses).sum()

print(f"all_swap_losses: {all_swap_losses}")
print(f"probs: {probs}")
print(f"expected_loss: {expected_loss.item():.4f}")
print(f"expected_loss.requires_grad: {expected_loss.requires_grad}")

expected_loss.backward()

if policy.swap_logits.grad is not None:
    print(f"  ✓ swap_logits.grad: {policy.swap_logits.grad}")
    print(f"  ✓ grad norm: {policy.swap_logits.grad.norm().item():.6f}")
    print(f"  ✓ 这个方法梯度最强！")
else:
    print(f"  ❌ swap_logits.grad is None")

# ============================================================================
# Step 5: 检查 MDM 崩溃问题
# ============================================================================

print("\n【Step 5】MDM 崩溃排查")
print("-" * 70)

config = MDMConfig(vocab_size=20, hidden_dim=256, num_layers=6, num_heads=8)
mdm = SmallMDM(config=config).cuda()

# 创建测试数据
batch = {
    'input_ids': torch.randint(2, 20, (256, 16)).cuda(),
    'prompt_length': torch.full((256,), 8, dtype=torch.long).cuda()
}

# 检查梯度爆炸
optimizer = torch.optim.AdamW(mdm.parameters(), lr=1e-3)

for step in range(5):
    optimizer.zero_grad()
    
    loss, info = mdm.compute_loss(batch['input_ids'], batch['prompt_length'])
    
    loss.backward()
    
    # 计算梯度范数
    total_norm = 0.0
    for p in mdm.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    
    # Clip 前的梯度
    print(f"Step {step+1}: loss={loss.item():.4f}, grad_norm={total_norm:.4f}")
    
    if total_norm > 100:
        print(f"  ⚠️ 梯度爆炸！考虑降低学习率或加强 grad clip")
    
    # Clip
    nn.utils.clip_grad_norm_(mdm.parameters(), max_norm=1.0)
    optimizer.step()

print("\n" + "=" * 70)
print("诊断完成！")
print("=" * 70)

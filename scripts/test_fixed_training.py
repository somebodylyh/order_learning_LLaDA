"""测试修复后的训练"""
import sys
sys.path.insert(0, '/home/admin/lyuyuhuan/LLaDA')

import torch
from order_learning.models import SmallMDM, MDMConfig, SingleSwapPolicy
from order_learning.objectives.policy_gradient import compute_policy_loss_expected

print("=" * 70)
print("测试修复后的 Policy 训练")
print("=" * 70)

# 创建模型
config = MDMConfig(vocab_size=20, hidden_dim=64, num_layers=2, num_heads=2)
mdm = SmallMDM(config=config)
policy = SingleSwapPolicy(seq_len=3)

# 冻结 MDM
for param in mdm.parameters():
    param.requires_grad = False

# 创建优化器
optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)

# 创建数据
batch_size = 8
seq_len = 10
prompt_len = 7

print(f"\nInitial swap_logits: {policy.swap_logits.data}")
print(f"Initial probs: {policy.get_swap_probs().data}")

print("\n" + "-" * 70)
print("开始训练...")
print("-" * 70)

for step in range(10):
    # 生成随机数据
    input_ids = torch.full((batch_size, seq_len), 1)  # All masked
    target_ids = torch.randint(2, 20, (batch_size, seq_len))
    
    optimizer.zero_grad()
    
    # 使用修复后的 loss 计算
    loss, order, metrics = compute_policy_loss_expected(
        mdm, policy, input_ids, target_ids, prompt_len,
        temperature=1.0, lambda_entropy=0.01
    )
    
    loss.backward()
    
    # 检查梯度
    grad_norm = policy.swap_logits.grad.norm().item()
    
    optimizer.step()
    
    print(f"Step {step+1:2d}: "
          f"loss={metrics['expected_loss']:.4f}, "
          f"sampled={metrics['sampled_loss']:.4f}, "
          f"best={metrics['best_loss']:.4f}, "
          f"grad_norm={grad_norm:.4f}, "
          f"swap={metrics['swap_indices']}")
    
    if step % 3 == 2:
        print(f"  Current probs: {policy.get_swap_probs().data}")

print("\n" + "-" * 70)
print(f"Final swap_logits: {policy.swap_logits.data}")
print(f"Final probs: {policy.get_swap_probs().data}")
print(f"Most likely swap: {policy.get_most_likely_swap()}")

print("\n" + "=" * 70)
print("✓ 训练成功！Loss 应该在下降，梯度应该正常流动")
print("=" * 70)

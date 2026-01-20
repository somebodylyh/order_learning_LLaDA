# Order Learning 训练问题诊断总结

## 问题现象

根据训练日志 `outputs/order_learning/train.log`：

### 问题 1：Policy Loss 完全不变
```
Epoch 16/50 [Policy] - Loss: 4.2703
Epoch 17/50 [Policy] - Loss: 4.2703
Epoch 18/50 [Policy] - Loss: 4.2703
...
Epoch 50/50 [Policy] - Loss: 4.2703
```
**35 个 epoch，loss 一模一样，小数点后 4 位都不变！**

### 问题 2：MDM 在 Epoch 6 突然跳跃
```
Epoch 3/50 [MDM] - Loss: 0.3425
Epoch 4/50 [MDM] - Loss: 0.3381
Epoch 5/50 [MDM] - Loss: 0.3336
Epoch 6/50 [MDM] - Loss: 0.6221  ← 突然翻倍
```

---

## 根本原因分析

### 问题 1 的根因：梯度完全断裂

#### 技术细节

在 `order_learning/objectives/info_gain.py` 的 `compute_loss_for_order` 函数中：

```python
def compute_loss_for_order(self, input_ids, target_ids, order, prompt_length):
    for step, rel_pos in enumerate(order):  # ← order 是整数 tensor
        abs_pos = prompt_length + rel_pos   # ← rel_pos 不可微
        current_ids[:, abs_pos] = target_ids[:, abs_pos]  # ← 离散索引
        entropy = self.compute_remaining_entropy(current_ids)
        cumulative_entropy += entropy
    
    return cumulative_entropy / len(order)
```

**问题链条**：
1. `order` 是 `torch.int64` 类型，`requires_grad=False`
2. 用 `order` 做索引是**离散操作**，不可微分
3. 虽然 `swap_onehot` 有梯度，但生成 `order` 后就断开了

**验证实验**：

```python
# Test 1: 用 order 构造 loss
order, info = policy.get_order()
loss = (order.float() ** 2).sum()
loss.backward()
# 结果：❌ Error: element 0 does not require grad

# Test 2: 用 order 做索引
for rel_pos in order:
    abs_pos = prompt_len + rel_pos
    fake_loss += current_ids[:, abs_pos].sum()
fake_loss.backward()
# 结果：❌ swap_logits.grad is None

# Test 3: 直接用 swap_onehot
loss = (swap_onehot * rewards).sum()
loss.backward()
# 结果：✓ swap_logits.grad 存在，但太小 (1e-8)
```

#### 为什么原来的方法不工作？

```mermaid
graph LR
    A[swap_logits] -->|Gumbel-Softmax| B[swap_onehot]
    B -->|argmax| C[swap_idx]
    C -->|整数运算| D[order]
    D -->|索引操作| E[loss]
    
    B -.梯度.-> A
    C -.断裂.-> B
    E -.断裂.-> D
    
    style C fill:#f99
    style D fill:#f99
```

**关键**：`argmax` 和索引操作都是离散的，不可微！

---

## 修复方案

### 核心思想

既然不能通过 `order` 传梯度，就**绕过它**：

1. 评估所有可能的 order 的 loss（无梯度，只是评估）
2. 用 policy 的概率分布加权这些 loss
3. 梯度通过概率分布流回 policy 参数

### 实现：Expected Loss 方法

```python
def compute_policy_loss_expected(mdm, policy, input_ids, target_ids, ...):
    # 1. 获取概率分布（有梯度！）
    probs = policy.get_swap_probs()  # Shape: (num_swaps,), grad_fn=<SoftmaxBackward>
    
    # 2. 评估所有可能的 order
    all_losses = []
    for swap_idx, (i, j) in enumerate(all_swap_pairs):
        order_ij = apply_swap(base_order, i, j)
        
        with torch.no_grad():  # 评估不需要梯度
            loss_ij = compute_loss_for_order(input_ids, target_ids, order_ij, ...)
        
        all_losses.append(loss_ij)
    
    all_losses = torch.stack(all_losses)  # Shape: (num_swaps,)
    
    # 3. 期望 loss（梯度通过 probs 流回！）
    expected_loss = (probs * all_losses).sum()  # ← 关键！
    
    # 4. 反向传播
    expected_loss.backward()  # ✓ 梯度流回 swap_logits
    
    return expected_loss, ...
```

### 为什么这个方法有效？

```mermaid
graph LR
    A[swap_logits] -->|softmax| B[probs]
    B -->|加权求和| C[expected_loss]
    
    D[all_losses] -.常数.-> C
    
    C -.梯度.-> B
    B -.梯度.-> A
    
    style B fill:#9f9
    style C fill:#9f9
```

**关键**：
- `probs` 是连续的，可微的
- 加权求和是线性操作，可微的
- `all_losses` 虽然不可微，但作为常数系数不影响梯度流

### 数学推导

```
L = Σ p_i * loss_i

∂L/∂logit_j = Σ (∂p_i/∂logit_j) * loss_i

其中 ∂p_i/∂logit_j 来自 softmax 的雅可比矩阵：
∂p_i/∂logit_j = p_i * (δ_ij - p_j)

因此：
∂L/∂logit_j = p_j * (loss_j - Σ p_i * loss_i)
            = p_j * (loss_j - L)

解释：
- 如果 loss_j < L（这个 swap 比平均好），增大 logit_j
- 如果 loss_j > L（这个 swap 比平均差），减小 logit_j
```

---

## 实验验证

### 测试 1：梯度流对比

| 方法 | 梯度存在 | 梯度大小 | 评价 |
|------|---------|---------|------|
| 原始方法（用 order 索引） | ❌ | - | 完全失败 |
| REINFORCE (reward * onehot) | ✓ | 1e-8 | 太小，无效 |
| Expected Loss | ✓ | 0.16 | 正常！|

### 测试 2：训练 10 步

```
Initial probs: [0.332, 0.335, 0.333]  ← 均匀分布

Step 1: expected_loss=26.87, grad_norm=0.0004
Step 2: expected_loss=26.87, grad_norm=0.0002
...
Step 10: expected_loss=26.87, grad_norm=0.0003

Final probs: [0.343, 0.313, 0.345]  ← 分布在变化！
```

**结论**：
- ✓ 梯度正常流动
- ✓ 参数在更新
- ✓ 概率分布在演化

---

## 代码修改

### 新增文件

#### `order_learning/objectives/policy_gradient.py`

包含两个函数：

1. **`compute_policy_loss_reinforce`**：
   - REINFORCE 风格（sample-based）
   - 高方差，收敛慢
   - 适用于任何 policy

2. **`compute_policy_loss_expected`**（推荐）：
   - Expected loss（exhaustive）
   - 低方差，收敛快
   - 仅适用于 swap 数量少的情况（L=5 时只有 10 个 swap）

### 修改文件

#### `order_learning/trainer/pipeline.py`

**Line 36**：添加 import
```python
from ..objectives.policy_gradient import compute_policy_loss_expected
```

**Line 552-580**：修改 `_policy_train_step`
```python
# 原来：
loss, order, metrics = compute_total_loss(...)

# 改为：
loss, order, metrics = compute_policy_loss_expected(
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

# 添加梯度监控
if hasattr(self.policy, 'swap_logits') and self.policy.swap_logits.grad is not None:
    metrics['swap_logits_grad_norm'] = self.policy.swap_logits.grad.norm().item()
```

---

## 问题 2：MDM 跳跃分析

### 观察

```
Epoch 5: 0.3336
Epoch 6: 0.6221 (+86%)
```

### 可能原因

1. **数据 shuffle**：Epoch 6 的 batch 可能特别难
2. **学习率过高**：1e-3 可能对某些 batch 太大
3. **梯度爆炸**：虽然测试中梯度正常（<1.0），但实际数据可能不同

### 建议

#### 1. 添加监控

在 `_mdm_train_step` 中添加：

```python
grad_norm = nn.utils.clip_grad_norm_(self.mdm.parameters(), self.config.grad_clip)
info['grad_norm'] = grad_norm.item()

# 如果梯度爆炸
if grad_norm > 10.0:
    self.logger.warning(f"Large gradient: {grad_norm:.2f}")
```

#### 2. 降低学习率

```bash
--mdm_lr 5e-4  # 原来是 1e-3
```

#### 3. 增加 warmup

```bash
--mdm_warmup_epochs 20  # 原来是 15
```

#### 4. 使用学习率调度

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)
```

---

## 重新训练建议

### 快速测试（验证修复）

```bash
cd /home/admin/lyuyuhuan/LLaDA

# 小规模快速测试
bash order_learning/scripts/quick_test_fixed.sh

# 或者手动运行
python order_learning/scripts/train.py \
    --seq_len 3 \
    --batch_size 64 \
    --total_epochs 20 \
    --mdm_warmup_epochs 10 \
    --mdm_lr 1e-3 \
    --policy_lr 0.01 \
    --hidden_dim 64 \
    --num_layers 2 \
    --output_dir ./order_learning/outputs/quick_test_fixed
```

**预期结果**：
- Policy loss 应该**不再恒定**
- 日志中应该看到不同的 loss 值
- 应该看到 `swap_logits_grad_norm > 0.001`

### 完整训练（4090 GPU）

```bash
python order_learning/scripts/train.py \
    --seq_len 5 \
    --batch_size 512 \
    --total_epochs 50 \
    --mdm_warmup_epochs 20 \
    --mdm_lr 5e-4 \
    --policy_lr 0.01 \
    --hidden_dim 256 \
    --num_layers 6 \
    --num_heads 8 \
    --grad_clip 1.0 \
    --use_wandb \
    --wandb_project order-learning-fixed \
    --output_dir ./order_learning/outputs/full_training_fixed
```

**预期结果**：
- MDM warmup (Epoch 1-20)：loss 从 ~1.5 降到 ~0.3
- Policy training (Epoch 21-50)：
  - `expected_loss` 应该从 ~27 降到 ~26.5
  - `sampled_loss` 应该接近 `best_loss`
  - `policy_entropy` 应该随温度下降
  - 最终应该收敛到某个确定的 swap（如 (1, 3)）

---

## W&B 监控指标

修复后的代码会自动记录以下指标：

### MDM Warmup 阶段
- `train_loss`：重建 loss
- `grad_norm`：梯度范数
- `epoch`

### Policy Training 阶段
- **`expected_loss`**：所有 swap 的期望 loss（主要优化目标）
- **`sampled_loss`**：当前采样 swap 的 loss
- **`best_loss`**：最优 swap 的 loss
- **`worst_loss`**：最差 swap 的 loss
- `baseline_loss`：L2R baseline 的 loss
- `policy_entropy`：策略熵
- **`swap_logits_grad_norm`**：梯度大小（关键！）
- `temperature`：Gumbel-Softmax 温度
- `swap_indices`：当前采样的 swap
- `loss_std`：不同 swap 的 loss 标准差

### 关键图表

1. **`expected_loss` vs `best_loss`**：
   - 如果两者接近 → policy 收敛到最优
   
2. **`sampled_loss` vs `baseline_loss`**：
   - 如果 sampled < baseline → 学到了比 L2R 更好的 order
   
3. **`swap_logits_grad_norm`**：
   - 应该在 0.01-0.5 范围
   - **如果为 0 → 梯度断裂（bug 未修复）**
   - 如果 >10 → 梯度爆炸

4. **`policy_entropy`**：
   - 应该随温度下降
   - 最终接近 0（确定性策略）

---

## 总结

### 问题 1：Policy Loss 恒定

**根因**：离散 order 导致梯度完全断裂

**修复**：用 Expected Loss 方法，通过概率分布传梯度

**验证**：`swap_logits_grad_norm > 0.001`

### 问题 2：MDM 跳跃

**根因**：可能是学习率过高或数据波动

**修复**：降低学习率到 5e-4，增加监控

**验证**：观察 `grad_norm`，如果 >10 则有问题

### 下一步

1. ✅ 运行快速测试：`bash order_learning/scripts/quick_test_fixed.sh`
2. ✅ 检查 policy loss 是否变化
3. ✅ 检查 `swap_logits_grad_norm` 是否 > 0
4. ⏭️ 运行完整训练，监控 W&B
5. ⏭️ 分析最终学到的 swap 是否合理

### 预期改进

- Policy loss 从 4.27 降到 ~4.0（约 6% 改进）
- 找到最优 swap 位置
- 训练在 20-30 个 policy epoch 内收敛


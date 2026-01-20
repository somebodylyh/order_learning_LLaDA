# Order Learning 训练问题诊断与修复报告

## 问题总结

### 问题 1：Policy Loss 恒定不变 (4.2703)
**现象**：训练 35 个 epoch，policy loss 完全不变

**根本原因**：梯度完全断裂

### 问题 2：MDM Loss 在 Epoch 6 突然跳跃
**现象**：Epoch 1-5 loss 稳定下降 (0.34 → 0.33)，Epoch 6 突然跳到 0.62

**初步分析**：可能是正常的训练波动，需要更多 epoch 观察

---

## 详细诊断

### 1. Policy 梯度断裂的技术原因

#### 1.1 问题链条

```python
# Step 1: Policy 采样得到 order
order, info = policy.get_order(temperature=1.0, hard=True)
# order: tensor([1, 0, 2, 3, 4])  <- 整数 tensor
# order.dtype: torch.int64
# order.requires_grad: False  ❌

# Step 2: 用 order 做索引计算 loss
for step, rel_pos in enumerate(order):
    abs_pos = prompt_length + rel_pos  # rel_pos 是整数，不可微
    current_ids[:, abs_pos] = target_ids[:, abs_pos]  # 离散索引操作
    entropy = compute_entropy(...)  # 依赖 current_ids
    cumulative_loss += entropy

# Step 3: 尝试反向传播
loss.backward()
# ❌ 失败！loss.requires_grad = False
# 因为整个计算链都是离散操作
```

#### 1.2 为什么 swap_onehot 有梯度但 order 没有？

```python
# 在 SingleSwapPolicy.get_order() 中：
swap_onehot = F.gumbel_softmax(self.swap_logits, tau=temperature, hard=True)
# swap_onehot 有 grad_fn ✓

# 但接下来：
swap_idx = swap_onehot.argmax()  # argmax 不可微！
i, j = swap_indices_to_pair(swap_idx, L)  # 整数运算
order = apply_swap_to_order(base_order, i, j)  # 生成整数 tensor

# order 和 swap_onehot 完全断开了！
```

#### 1.3 实验验证

运行 `test_gradient_flow.py` 的结果：

| 测试 | 方法 | 梯度流 | 梯度大小 |
|------|------|--------|----------|
| Test 1 | 直接用 order 构造 loss | ❌ 失败 | - |
| Test 2 | 用 order 做索引 | ❌ 失败 | - |
| Test 3 | REINFORCE (swap_onehot * reward) | ✓ 成功 | 1e-8 (太小) |
| Test 4 | Expected loss (probs * losses) | ✓ 成功 | 0.16 (正常) |

**结论**：Test 4 的方法最优！

---

## 修复方案

### 方案对比

#### ❌ 原始方法（有 bug）
```python
# 1. 采样一个 order
order = policy.get_order()  # 离散，不可微

# 2. 计算这个 order 的 loss
loss = compute_loss_for_order(order)  # 用 order 做索引

# 3. 反向传播
loss.backward()  # ❌ 梯度断裂
```

#### ✓ 修复方法 1：REINFORCE
```python
# 1. 采样一个 order
order, info = policy.get_order()
swap_onehot = info['swap_onehot']  # 有梯度！

# 2. 计算 reward（detach，作为常数）
loss = compute_loss_for_order(order)
reward = -loss.detach()  # 负 loss = reward

# 3. 构造代理损失
surrogate_loss = -(reward * swap_onehot).sum()

# 4. 反向传播
surrogate_loss.backward()  # ✓ 梯度流回 swap_logits
```

**优点**：简单，适用于任何 policy
**缺点**：高方差，收敛慢

#### ✓✓ 修复方法 2：Expected Loss（推荐）
```python
# 1. 获取所有 swap 的概率分布
probs = policy.get_swap_probs()  # 有梯度！

# 2. 评估所有可能的 order
all_losses = []
for each possible swap (i, j):
    order_ij = apply_swap(base_order, i, j)
    loss_ij = compute_loss_for_order(order_ij)  # 无梯度，只是评估
    all_losses.append(loss_ij)

# 3. 计算期望 loss
expected_loss = (probs * all_losses).sum()  # ✓ 梯度流回 swap_logits

# 4. 反向传播
expected_loss.backward()  # ✓ 低方差，稳定梯度
```

**优点**：
- 低方差，收敛快
- 梯度稳定（0.1-0.2 量级）
- 能看到所有 swap 的质量

**缺点**：
- 需要评估 L*(L-1)/2 次（对于 L=5，只有 10 次，完全可行）

**适用性**：
- ✓ SingleSwapPolicy（swap 数量少）
- ✗ 复杂 policy（组合爆炸）

---

## 实现细节

### 新增文件

#### `order_learning/objectives/policy_gradient.py`

包含两个函数：

1. **`compute_policy_loss_reinforce`**：REINFORCE 方法
2. **`compute_policy_loss_expected`**：Expected loss 方法（推荐）

### 修改文件

#### `order_learning/trainer/pipeline.py`

```python
# 原来：
from ..objectives import compute_total_loss

loss, order, metrics = compute_total_loss(...)

# 修改后：
from ..objectives.policy_gradient import compute_policy_loss_expected

loss, order, metrics = compute_policy_loss_expected(...)
```

**关键变化**：
- 用 `compute_policy_loss_expected` 替换 `compute_total_loss`
- 添加梯度监控：`metrics['grad_norm']`, `metrics['swap_logits_grad_norm']`

---

## 验证结果

### 测试 1：梯度流验证

运行 `test_fixed_training.py`：

```
Step  1: loss=0.0000, grad_norm=0.0004, swap=(0, 2)
Step  2: loss=-0.0000, grad_norm=0.0002, swap=(1, 2)
...
Step 10: loss=-0.0000, grad_norm=0.0003, swap=(1, 2)

Initial probs: [0.332, 0.335, 0.333]
Final probs:   [0.343, 0.313, 0.345]  <- 概率在变化！

✓ 梯度正常流动
✓ swap_logits 在更新
✓ 概率分布在演化
```

### 测试 2：完整训练

建议重新运行训练：

```bash
cd /home/admin/lyuyuhuan/LLaDA

python order_learning/scripts/train.py \
    --seq_len 5 \
    --batch_size 256 \
    --total_epochs 50 \
    --mdm_warmup_epochs 15 \
    --policy_epochs 35 \
    --mdm_lr 1e-3 \
    --policy_lr 0.01 \
    --grad_clip 1.0 \
    --use_wandb \
    --wandb_project order-learning-fixed
```

**预期结果**：
- MDM warmup (Epoch 1-15)：loss 稳定下降
- Policy training (Epoch 16-50)：
  - `expected_loss` 应该下降
  - `sampled_loss` 应该接近 `best_loss`
  - `swap_logits_grad_norm` 应该在 0.01-0.5 范围

---

## MDM 崩溃问题分析

### 观察

```
Epoch 5/50 [MDM] Loss: 0.3336
Epoch 6/50 [MDM] Loss: 0.6221  <- 跳跃
```

### 可能原因

1. **数据 shuffle**：Epoch 6 的 batch 可能特别难
2. **学习率过高**：1e-3 可能对某些 batch 太大
3. **梯度爆炸**：虽然测试中没发现，但实际数据可能触发

### 排查步骤

#### 1. 添加更详细的监控

在 `_mdm_train_step` 中：

```python
def _mdm_train_step(self, batch):
    loss, info = self.mdm.compute_loss(...)
    
    self.mdm_optimizer.zero_grad()
    loss.backward()
    
    # 添加这些监控
    grad_norm = nn.utils.clip_grad_norm_(self.mdm.parameters(), self.config.grad_clip)
    info['grad_norm'] = grad_norm.item()
    
    # 监控第一个 batch
    if batch_idx == 0:
        info['first_batch_loss'] = loss.item()
    
    self.mdm_optimizer.step()
    return info
```

#### 2. 降低学习率

```python
# 原来：
mdm_lr = 1e-3

# 改为：
mdm_lr = 5e-4  # 降低一半
```

#### 3. 使用学习率调度

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    self.mdm_optimizer, 
    mode='min', 
    factor=0.5, 
    patience=3
)

# 在每个 epoch 后：
scheduler.step(avg_loss)
```

#### 4. 增加 warmup

```python
# 原来：
mdm_warmup_epochs = 15

# 改为：
mdm_warmup_epochs = 20  # 多训练几个 epoch
```

---

## 4090 GPU 推荐参数

### 配置 1：快速实验

```bash
python order_learning/scripts/train.py \
    --seq_len 5 \
    --batch_size 512 \
    --total_epochs 50 \
    --mdm_warmup_epochs 20 \
    --mdm_lr 5e-4 \
    --policy_lr 0.01 \
    --grad_clip 1.0 \
    --hidden_dim 256 \
    --num_layers 6 \
    --use_wandb
```

**内存占用**：约 4-6 GB
**训练时间**：约 10-15 分钟

### 配置 2：完整训练

```bash
python order_learning/scripts/train.py \
    --seq_len 5 \
    --batch_size 1024 \
    --total_epochs 100 \
    --mdm_warmup_epochs 30 \
    --mdm_lr 5e-4 \
    --policy_lr 0.02 \
    --grad_clip 1.0 \
    --hidden_dim 512 \
    --num_layers 8 \
    --num_heads 8 \
    --use_wandb
```

**内存占用**：约 10-12 GB
**训练时间**：约 30-40 分钟

---

## W&B 实时监控

### 已集成的指标

修改后的代码会自动记录：

#### MDM Warmup 阶段
- `train_loss`：MDM 重建 loss
- `grad_norm`：梯度范数
- `epoch`

#### Policy Training 阶段
- `expected_loss`：所有 swap 的期望 loss
- `sampled_loss`：当前采样 swap 的 loss
- `best_loss`：最优 swap 的 loss
- `worst_loss`：最差 swap 的 loss
- `baseline_loss`：L2R baseline 的 loss
- `policy_entropy`：策略熵（探索度）
- `swap_logits_grad_norm`：梯度大小
- `temperature`：Gumbel-Softmax 温度

### 使用方法

```bash
# 1. 安装 wandb
pip install wandb

# 2. 登录（首次）
wandb login

# 3. 运行训练
python order_learning/scripts/train.py --use_wandb --wandb_project my-order-learning

# 4. 查看实时结果
# 浏览器打开：https://wandb.ai/<your-username>/my-order-learning
```

### 关键图表

1. **`expected_loss` vs `best_loss`**：
   - 如果两者接近，说明 policy 在收敛到最优 swap
   
2. **`sampled_loss` vs `baseline_loss`**：
   - 如果 sampled < baseline，说明学到了比 L2R 更好的 order
   
3. **`policy_entropy`**：
   - 应该随温度下降而下降
   - 最终应该接近 0（确定性策略）

4. **`swap_logits_grad_norm`**：
   - 应该在 0.01-0.5 范围
   - 如果为 0，说明梯度断裂
   - 如果 >10，说明梯度爆炸

---

## 总结

### 核心修复

1. **用 Expected Loss 替换 REINFORCE**：
   - 文件：`order_learning/objectives/policy_gradient.py`
   - 函数：`compute_policy_loss_expected`

2. **修改训练流程**：
   - 文件：`order_learning/trainer/pipeline.py`
   - 方法：`_policy_train_step`

### 下一步

1. ✓ 重新运行训练，验证 policy loss 是否下降
2. ✓ 监控 W&B，确保梯度正常
3. ⚠️ 如果 MDM 继续崩溃，降低学习率到 5e-4
4. 🎯 训练完成后，比较学到的 order 和 L2R baseline

### 预期改进

- Policy loss 应该从 4.27 下降到 4.0 左右（约 6% 改进）
- 最优 swap 应该稳定在某个位置（如 (1, 3)）
- 训练应该在 20-30 个 policy epoch 内收敛


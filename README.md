# 遮罩扩散模型顺序学习 (Order Learning for Masked Diffusion Models)

本项目实现了针对遮罩扩散模型（MDM）的解遮罩顺序学习实验，受 LLaDA 项目启发。核心思想是学习**最优的解遮罩顺序**，而不是使用固定的左到右或随机顺序。

## 项目概述

传统的自回归模型按照固定顺序生成token（如左到右），而遮罩扩散模型可以并行预测所有位置，但在迭代解遮罩过程中仍需选择顺序。本项目探索**学习最优解遮罩顺序**的方法，通过信息增益等目标函数来优化顺序策略。

### 核心创新

1. **两阶段训练流程**：
   - 阶段1：MDM 预热训练（标准随机遮罩）
   - 阶段2：顺序策略训练（冻结 MDM，训练顺序策略）

2. **信息增益目标函数**：
   - 基于熵的减少来衡量顺序质量
   - 学习到的顺序应该最大化每一步的信息增益

3. **单交换策略（SingleSwapPolicy）**：
   - 在基础左到右顺序上学习单个交换操作
   - 使用 Gumbel-Softmax 实现可微采样
   - 支持温度退火策略

## 项目结构

```
order_learning/
├── configs/                    # 配置文件
│   ├── __init__.py
│   └── default.yaml           # 默认实验配置
├── data/                      # 数据集模块
│   ├── __init__.py
│   └── arithmetic.py          # 算术数据集（加法、乘法等）
├── models/                    # 模型定义
│   ├── __init__.py
│   ├── small_mdm.py          # 小规模 MDM 模型
│   └── order_policy.py       # 顺序策略网络
├── objectives/                # 目标函数
│   ├── __init__.py
│   └── info_gain.py          # 信息增益目标函数
├── trainer/                   # 训练模块
│   ├── __init__.py
│   └── pipeline.py           # 训练流程
├── utils/                     # 工具函数
│   ├── __init__.py
│   ├── logging.py            # 日志工具
│   ├── evaluation.py         # 评估工具
│   └── visualization.py      # 可视化工具
├── scripts/                   # 脚本
│   ├── __init__.py
│   └── train.py              # 训练入口脚本
├── requirements.txt           # 依赖包
├── __init__.py               # 包初始化
└── README.md                 # 本文档
```

## 安装

### 环境要求

- Python >= 3.8
- PyTorch >= 2.0
- CUDA（可选，用于 GPU 加速）

### 安装步骤

**方法 1：使用 pip 安装（推荐）**

```bash
# 进入项目目录
cd order_learning

# 安装依赖（与 LLaDA 对齐）
pip install -r requirements.txt
```

**方法 2：网络问题时的替代安装**

如果遇到网络连接问题，可以尝试以下方法：

**选项 A：使用 conda 安装 PyTorch（推荐用于网络受限环境）**
```bash
# 先使用 conda 安装 PyTorch 和 NumPy
conda install pytorch numpy -c pytorch

# 然后安装其他依赖
pip install transformers==4.38.2 datasets pyyaml matplotlib tqdm wandb
```

**选项 B：使用国内镜像源**
```bash
# 使用清华镜像源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 或使用阿里云镜像源
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

**选项 C：离线安装**
```bash
# 1. 在有网络的机器上下载依赖包
pip download -r requirements.txt -d packages/

# 2. 将 packages 目录复制到目标机器
# 3. 在目标机器上安装
pip install --no-index --find-links packages/ -r requirements.txt
```

### 依赖包（与 LLaDA 对齐）

主要依赖包括：
- `torch >= 2.0` - PyTorch 深度学习框架（与 LLaDA 相同）
- `transformers == 4.38.2` - Transformers 库（**与 LLaDA 对齐，固定版本**）
- `numpy >= 1.21` - 数值计算（与 LLaDA 相同）
- `datasets` - 数据集加载工具
- `pyyaml >= 6.0` - YAML 配置解析
- `matplotlib >= 3.5` - 可视化（可选）
- `tqdm >= 4.60` - 进度条
- `wandb` - 实验跟踪（可选）

## 快速开始

### 基础训练（两阶段流程）

训练采用两阶段方法：
1. **MDM 预热**：使用标准随机遮罩训练 MDM
2. **策略训练**：冻结 MDM，使用信息增益目标训练顺序策略

```bash
# 使用默认设置运行
python -m order_learning.scripts.train

# 快速测试运行（少量数据和轮次）
python -m order_learning.scripts.train \
    --n_train 100 \
    --n_test 20 \
    --total_epochs 5 \
    --mdm_warmup_epochs 2
```

### 自定义配置

```bash
python -m order_learning.scripts.train \
    --n_train 10000 \
    --n_test 1000 \
    --max_val 99 \
    --batch_size 64 \
    --total_epochs 100 \
    --mdm_warmup_epochs 30 \
    --hidden_dim 128 \
    --experiment_name my_experiment
```

### 使用配置文件（JSON）

```bash
# 创建或修改配置文件
# 然后使用 --config 参数指定
python -m order_learning.scripts.train --config path/to/config.json
```

### 直接运行训练流程

您也可以直接运行训练流程模块：

```bash
python -m order_learning.trainer.pipeline
```

## 核心组件

### 1. SmallMDM (`models/small_mdm.py`)

小规模遮罩扩散模型，遵循 LLaDA 架构原则：

- **双向 Transformer 编码器**（无因果掩码）
- **训练时可变遮罩比例**
- **迭代解遮罩生成**

**关键特性**：
- 支持正弦位置编码和可学习位置编码
- 可配置的隐藏维度、层数、注意力头数
- 实现 LLaDA 风格的归一化损失（按遮罩比例归一化）

**使用示例**：
```python
from order_learning.models import SmallMDM, MDMConfig

config = MDMConfig(
    vocab_size=20,
    hidden_dim=128,
    num_layers=4,
    num_heads=4
)
model = SmallMDM(config=config)
```

### 2. OrderPolicy (`models/order_policy.py`)

顺序策略模块，学习最优解遮罩顺序：

**当前实现**：
- **SingleSwapPolicy**：学习单个交换操作（基于 L2R 顺序）
  - 使用 Gumbel-Softmax 进行可微采样
  - 支持温度退火
  - 参数空间：L*(L-1)/2 个可能的交换

**未来扩展**（占位符已提供）：
- `MultiSwapPolicy`：多交换策略
- `AdaptiveOrderPolicy`：自适应顺序策略（基于当前状态）
- `LearnedPermutationPolicy`：直接学习排列矩阵

**使用示例**：
```python
from order_learning.models import SingleSwapPolicy

policy = SingleSwapPolicy(seq_len=8)

# 获取解遮罩顺序
order, info = policy.get_order(temperature=1.0, hard=True)
print(f"顺序: {order.tolist()}")
print(f"交换位置: {info['swap_indices']}")

# 获取概率分布
probs = policy.get_swap_probs()
top_swaps = policy.get_top_k_swaps(5)
```

### 3. InformationGainObjective (`objectives/info_gain.py`)

基于信息论的目标函数：

**核心思想**：
- 测量每一步解遮罩后的熵减少
- 好的顺序应该最大化信息增益（减少剩余不确定性）
- 支持对比损失（与 L2R 和随机顺序对比）

**数学基础**：
- 熵：H(X) = -∑ p(x) * log(p(x))
- 信息增益：IG = H(之前) - H(之后)
- 目标：最小化累计剩余熵

**使用示例**：
```python
from order_learning.objectives import InformationGainObjective

objective = InformationGainObjective(
    mdm_model=model,
    mask_token_id=1
)

# 计算给定顺序的损失
loss = objective.compute_loss_for_order(
    input_ids=masked_input,
    target_ids=target,
    order=learned_order,
    prompt_length=prompt_len
)
```

### 4. OrderLearningTrainer (`trainer/pipeline.py`)

两阶段训练器：

**阶段 1：MDM 预热**
- 使用标准 MDM 损失（随机遮罩）
- 训练 MDM 参数

**阶段 2：策略训练**
- 冻结 MDM 参数
- 使用信息增益目标训练顺序策略
- 结合对比损失和熵正则化

**配置**：
使用 `TrainingConfig` 数据类管理所有超参数：
- 数据：`n_train`, `n_test`, `max_val`, `batch_size`
- 模型：`vocab_size`, `hidden_dim`, `num_layers`, `num_heads`
- 训练：`total_epochs`, `mdm_warmup_epochs`, `mdm_lr`, `policy_lr`
- 策略：`temperature_start`, `temperature_end`, `lambda_contrastive`

**使用示例**：
```python
from order_learning.trainer import OrderLearningTrainer, TrainingConfig

config = TrainingConfig(
    n_train=10000,
    n_test=1000,
    total_epochs=100,
    mdm_warmup_epochs=30
)

trainer = OrderLearningTrainer(config)
results = trainer.train()

print(f"最佳验证准确率: {results['best_val_accuracy']:.4f}")
print(f"学习到的交换: {results['order_analysis']['most_likely_swap']}")
```

## 配置说明

配置通过 `TrainingConfig` 数据类管理，支持保存/加载为 JSON：

```python
from order_learning.trainer import TrainingConfig

# 创建配置
config = TrainingConfig(
    # 数据配置
    n_train=10000,
    n_test=1000,
    max_val=99,
    batch_size=64,
    
    # 模型配置
    vocab_size=20,
    hidden_dim=128,
    num_layers=4,
    num_heads=4,
    dropout=0.1,
    
    # 训练配置
    total_epochs=100,
    mdm_warmup_epochs=30,
    mdm_lr=1e-3,
    policy_lr=1e-2,
    
    # 策略配置
    temperature_start=2.0,
    temperature_end=0.1,
    lambda_contrastive=0.1,
    lambda_entropy=0.01
)

# 保存配置
config.save('my_config.json')

# 加载配置
loaded_config = TrainingConfig.load('my_config.json')
```

### 配置参数详解

#### 数据配置
- `n_train`: 训练样本数量
- `n_test`: 测试样本数量
- `max_val`: 操作数的最大值（用于算术任务）
- `batch_size`: 批大小

#### 模型配置
- `vocab_size`: 词表大小（默认 20：数字 0-9 + 操作符 + 特殊 token）
- `hidden_dim`: Transformer 隐藏维度
- `num_layers`: Transformer 层数
- `num_heads`: 注意力头数
- `dropout`: Dropout 比例
- `max_seq_len`: 最大序列长度

#### 训练配置
- `total_epochs`: 总训练轮数
- `mdm_warmup_epochs`: MDM 预热轮数（阶段 1）
- `mdm_lr`: MDM 学习率
- `policy_lr`: 策略学习率
- `weight_decay`: 权重衰减
- `grad_clip`: 梯度裁剪阈值

#### 策略配置
- `temperature_start`: Gumbel-Softmax 初始温度
- `temperature_end`: Gumbel-Softmax 最终温度
- `temperature_schedule`: 温度调度方式（'exponential', 'linear', 'cosine'）
- `lambda_contrastive`: 对比损失权重
- `lambda_entropy`: 熵正则化权重
- `objective_type`: 目标类型（'info_gain' 或 'prediction_accuracy'）

## 实验

### 算术任务

默认任务为算术（加法/乘法），特点：
- 提供清晰的真实标签用于评估
- 通过 `num_digits` 可调整难度
- 便于可视化解遮罩顺序

**数据格式**：
- 输入格式：`"A op B ="`（如 "12+34="）
- 输出格式：`"C"`（如 "46"）
- Token 序列：字符级 tokenization

### 评估指标

训练器评估以下指标：
- **损失**：MDM 训练损失
- **准确率**：Token 级别的生成准确率
- **序列准确率**：完整序列匹配率
- **顺序分析**：学习到的交换位置和概率分布

### 可视化

项目提供可视化工具（`utils/visualization.py`）：
- 交换分布矩阵
- 熵轨迹
- 准确率曲线

## 使用示例

### 完整训练流程

```python
from order_learning.trainer import OrderLearningTrainer, TrainingConfig

# 1. 创建配置
config = TrainingConfig(
    n_train=10000,
    n_test=1000,
    total_epochs=100,
    mdm_warmup_epochs=30,
    batch_size=64,
    hidden_dim=128,
    experiment_name='my_experiment'
)

# 2. 创建训练器
trainer = OrderLearningTrainer(config)

# 3. 训练
results = trainer.train()

# 4. 分析结果
print(f"最佳验证准确率: {results['best_val_accuracy']:.4f}")
analysis = results['order_analysis']
print(f"最可能的交换: {analysis['most_likely_swap']}")
print(f"Top-5 交换: {analysis['top_5_swaps']}")
```

### 加载检查点继续训练

```python
# 训练器会自动保存检查点
# 可以加载检查点继续训练或评估

trainer = OrderLearningTrainer(config)
trainer.load_checkpoint('outputs/my_experiment/best_model.pt')

# 继续训练
results = trainer.train()
```

### 自定义顺序策略

```python
from order_learning.models import SingleSwapPolicy
from order_learning.objectives import compute_total_loss

# 创建策略
policy = SingleSwapPolicy(seq_len=8)

# 获取顺序（带温度采样）
order, info = policy.get_order(temperature=1.0, hard=True)

# 分析策略
probs = policy.get_swap_probs()
top_swaps = policy.get_top_k_swaps(5)
entropy = policy.entropy()
```

## 命令行参数

`scripts/train.py` 支持以下命令行参数：

**数据参数**：
- `--n_train`: 训练样本数（默认 10000）
- `--n_test`: 测试样本数（默认 1000）
- `--max_val`: 操作数最大值（默认 99）
- `--batch_size`: 批大小（默认 64）

**模型参数**：
- `--hidden_dim`: 隐藏维度（默认 128）
- `--num_layers`: Transformer 层数（默认 4）
- `--num_heads`: 注意力头数（默认 4）

**训练参数**：
- `--total_epochs`: 总轮数（默认 100）
- `--mdm_warmup_epochs`: MDM 预热轮数（默认 30）
- `--mdm_lr`: MDM 学习率（默认 1e-3）
- `--policy_lr`: 策略学习率（默认 1e-2）

**其他参数**：
- `--config`: 配置文件路径（JSON 格式）
- `--save_dir`: 保存目录（默认 './outputs'）
- `--experiment_name`: 实验名称（默认 'order_learning'）
- `--seed`: 随机种子（默认 42）
- `--resume`: 检查点路径（用于恢复训练）

## 扩展与开发

### 添加新的顺序策略

1. 继承 `OrderPolicy` 基类
2. 实现 `get_order()` 方法
3. 可选：实现 `entropy()` 等方法

示例：
```python
from order_learning.models import OrderPolicy

class MyCustomPolicy(OrderPolicy):
    def __init__(self, seq_len: int):
        super().__init__(seq_len)
        # 初始化你的参数
        
    def get_order(self, temperature: float = 1.0, hard: bool = True):
        # 实现你的顺序生成逻辑
        order = ...  # 你的顺序
        info = {...}  # 附加信息
        return order, info
```

### 添加新的目标函数

1. 实现计算损失的方法
2. 可选：实现对比损失
3. 在 `compute_total_loss()` 中集成

## 技术细节

### 温度调度

Gumbel-Softmax 使用温度参数控制采样的软硬程度：
- **高温度**：软采样，梯度流动更好
- **低温度**：硬采样，更接近离散行为

支持三种调度方式：
- `exponential`: 指数退火（推荐）
- `linear`: 线性退火
- `cosine`: 余弦退火

### 梯度流

训练策略时，MDM 参数被冻结（`requires_grad=False`），只有策略参数接收梯度。这是通过 `ModelFreezeContext` 实现的。

### 损失归一化

MDM 损失按照遮罩比例归一化（遵循 LLaDA 公式）：
```
loss = CE_loss / p_mask
```
其中 `p_mask = (1 - eps) * t + eps`，`t ~ Uniform(0, 1)`

## 故障排除

### 常见问题

1. **CUDA 内存不足**
   - 减小 `batch_size` 或 `hidden_dim`
   - 使用梯度累积

2. **训练不稳定**
   - 调整学习率（特别是 `policy_lr`）
   - 调整梯度裁剪阈值

3. **策略不收敛**
   - 检查温度调度是否合理
   - 增加 `mdm_warmup_epochs`
   - 调整对比损失权重

## 参考文献

- **LLaDA**: Large Language Diffusion with mAsked Diffusion
- **MDM**: Masked Diffusion Models
- **Gumbel-Softmax**: The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables

## 许可证

请查看项目许可证文件。

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 GitHub Issue
- 发送邮件至项目维护者

---

**注意**：本项目仍在开发中，API 可能会有变化。建议使用固定版本进行实验。

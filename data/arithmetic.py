'''
算术任务数据集 (Arithmetic Task Dataset)

用于MDM顺序学习实验的可控toy数据集。
算术任务具有明确的因果结构：A op B = C，其中C依赖于A和B。

特点:
    - 字符级tokenization
    - 支持变长数字（1-2位或1-3位），固定padding格式
    - 可配置操作符 (+, -, *, /)
    - 完整的位置语义分析
'''

import random
from typing import List, Tuple, Dict, Optional, Union
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Vocabulary 设计
# ============================================================

class Vocabulary:
    '''
    算术任务的词表管理类

    词表结构:
        [PAD]: 0  - 填充token
        [MASK]: 1 - 掩码token (用于MDM)
        [BOS]: 2  - 序列开始
        [EOS]: 3  - 序列结束
        0-9: 4-13 - 数字
        +: 14     - 加法
        -: 15     - 减法
        *: 16     - 乘法
        /: 17     - 除法 (整除)
        =: 18     - 等号
        _: 19     - 数字占位符 (用于固定长度padding)
    '''

    # 特殊token
    PAD = '[PAD]'
    MASK = '[MASK]'
    BOS = '[BOS]'
    EOS = '[EOS]'
    PLACEHOLDER = '_'  # 数字占位符

    def __init__(self):
        # 构建词表
        self.token2id = {
            '[PAD]': 0,
            '[MASK]': 1,
            '[BOS]': 2,
            '[EOS]': 3,
        }

        # 添加数字 0-9
        for i in range(10):
            self.token2id[str(i)] = 4 + i

        # 添加操作符
        self.token2id['+'] = 14
        self.token2id['-'] = 15
        self.token2id['*'] = 16
        self.token2id['/'] = 17
        self.token2id['='] = 18
        self.token2id['_'] = 19  # 数字占位符

        # 反向映射
        self.id2token = {v: k for k, v in self.token2id.items()}

        # 便捷属性
        self.pad_id = self.token2id['[PAD]']
        self.mask_id = self.token2id['[MASK]']
        self.bos_id = self.token2id['[BOS]']
        self.eos_id = self.token2id['[EOS]']
        self.placeholder_id = self.token2id['_']

        # 数字和操作符ID集合
        self.digit_ids = set(range(4, 14))
        self.operator_ids = {14, 15, 16, 17}  # +, -, *, /
        self.equals_id = 18

    def __len__(self) -> int:
        return len(self.token2id)

    def encode(self, char: str) -> int:
        '''将单个字符编码为token ID'''
        return self.token2id.get(char, self.pad_id)

    def decode(self, token_id: int) -> str:
        '''将token ID解码为字符'''
        return self.id2token.get(token_id, '?')

    def is_digit(self, token_id: int) -> bool:
        '''判断是否为数字token'''
        return token_id in self.digit_ids

    def is_operator(self, token_id: int) -> bool:
        '''判断是否为操作符token'''
        return token_id in self.operator_ids

    def is_special(self, token_id: int) -> bool:
        '''判断是否为特殊token (PAD, MASK, BOS, EOS)'''
        return token_id in {0, 1, 2, 3}


# 全局词表实例
VOCAB = Vocabulary()


# ============================================================
# Tokenization 函数
# ============================================================

def tokenize(text: str, vocab: Vocabulary = VOCAB) -> List[int]:
    '''
    将字符串转换为token ID序列

    Args:
        text: 输入字符串，如 "12+34=46"
        vocab: 词表实例

    Returns:
        token ID列表

    Example:
        >>> tokenize("12+34=46")
        [5, 6, 14, 7, 8, 18, 8, 10]  # 1,2,+,3,4,=,4,6
    '''
    tokens = []
    for char in text:
        if char in vocab.token2id:
            tokens.append(vocab.token2id[char])
        elif char == ' ':
            continue  # 跳过空格
        else:
            raise ValueError(f"未知字符: '{char}'")
    return tokens


def detokenize(token_ids: List[int], vocab: Vocabulary = VOCAB,
               skip_special: bool = True) -> str:
    '''
    将token ID序列转换回字符串

    Args:
        token_ids: token ID列表
        vocab: 词表实例
        skip_special: 是否跳过特殊token

    Returns:
        解码后的字符串
    '''
    chars = []
    for tid in token_ids:
        if skip_special and vocab.is_special(tid):
            continue
        if tid == vocab.placeholder_id:
            continue  # 跳过占位符
        chars.append(vocab.decode(tid))
    return ''.join(chars)


def format_number(num: int, width: int, vocab: Vocabulary = VOCAB) -> List[int]:
    '''
    将数字格式化为固定宽度的token序列（左侧用占位符填充）

    Args:
        num: 数字
        width: 目标宽度
        vocab: 词表实例

    Returns:
        固定长度的token列表

    Example:
        >>> format_number(42, 3)
        [19, 8, 6]  # _, 4, 2 (placeholder, 4, 2)
    '''
    num_str = str(abs(num))
    if len(num_str) > width:
        raise ValueError(f"数字 {num} 超过宽度 {width}")

    # 左侧填充占位符
    padded = '_' * (width - len(num_str)) + num_str
    return [vocab.token2id[c] for c in padded]


# ============================================================
# 数据生成函数
# ============================================================

def generate_expression(
    a: int,
    b: int,
    op: str,
    num_width: int,
    result_width: int,
    vocab: Vocabulary = VOCAB
) -> Tuple[List[int], List[int], int]:
    '''
    生成一个算术表达式的token序列

    Args:
        a: 第一个操作数
        b: 第二个操作数
        op: 操作符 (+, -, *, /)
        num_width: 操作数的固定宽度
        result_width: 结果的固定宽度
        vocab: 词表实例

    Returns:
        Tuple of (prompt_tokens, answer_tokens, result_value)
        - prompt_tokens: [A的数字] + [op] + [B的数字] + [=]
        - answer_tokens: [结果的数字]
        - result_value: 计算结果
    '''
    # 计算结果
    if op == '+':
        result = a + b
    elif op == '-':
        result = a - b
    elif op == '*':
        result = a * b
    elif op == '/':
        if b == 0:
            raise ValueError("除数不能为0")
        result = a // b  # 整除
    else:
        raise ValueError(f"未知操作符: {op}")

    # 构建prompt: A op B =
    prompt_tokens = []
    prompt_tokens.extend(format_number(a, num_width, vocab))
    prompt_tokens.append(vocab.token2id[op])
    prompt_tokens.extend(format_number(b, num_width, vocab))
    prompt_tokens.append(vocab.equals_id)

    # 构建answer: result
    answer_tokens = format_number(result, result_width, vocab)

    return prompt_tokens, answer_tokens, result


# ============================================================
# 位置语义分析
# ============================================================

@dataclass
class PositionSemantics:
    '''位置语义信息'''
    position: int       # 位置索引
    role: str          # 角色: 'bos', 'operand_a', 'operator', 'operand_b', 'equals', 'result', 'eos', 'pad'
    digit_index: int   # 在该数字中的索引 (从高位到低位，0-indexed)，非数字为-1
    is_prompt: bool    # 是否属于prompt部分

    def __repr__(self):
        return f"Pos{self.position}({self.role}, digit={self.digit_index}, prompt={self.is_prompt})"


def get_position_semantics(
    seq_len: int,
    num_width: int,
    result_width: int,
    include_bos: bool = True,
    include_eos: bool = True
) -> Dict[int, PositionSemantics]:
    '''
    返回每个位置的语义含义

    序列结构 (假设 num_width=2, result_width=3):
        [BOS] A1 A2 op B1 B2 = R1 R2 R3 [EOS] [PAD]...

    Args:
        seq_len: 序列总长度
        num_width: 操作数宽度
        result_width: 结果宽度
        include_bos: 是否包含BOS
        include_eos: 是否包含EOS

    Returns:
        位置到语义的映射字典
    '''
    semantics = {}
    pos = 0

    # BOS
    if include_bos:
        semantics[pos] = PositionSemantics(pos, 'bos', -1, True)
        pos += 1

    # Operand A
    for i in range(num_width):
        semantics[pos] = PositionSemantics(pos, 'operand_a', i, True)
        pos += 1

    # Operator
    semantics[pos] = PositionSemantics(pos, 'operator', -1, True)
    pos += 1

    # Operand B
    for i in range(num_width):
        semantics[pos] = PositionSemantics(pos, 'operand_b', i, True)
        pos += 1

    # Equals
    semantics[pos] = PositionSemantics(pos, 'equals', -1, True)
    pos += 1

    # Result (这是answer部分，不属于prompt)
    for i in range(result_width):
        semantics[pos] = PositionSemantics(pos, 'result', i, False)
        pos += 1

    # EOS
    if include_eos:
        semantics[pos] = PositionSemantics(pos, 'eos', -1, False)
        pos += 1

    # PAD
    while pos < seq_len:
        semantics[pos] = PositionSemantics(pos, 'pad', -1, False)
        pos += 1

    return semantics


# ============================================================
# ArithmeticDataset 类
# ============================================================

class ArithmeticDataset(Dataset):
    '''
    算术表达式数据集

    格式: "A op B = C" 转换为token序列

    示例:
        "12+34=46" -> [BOS, 1, 2, +, 3, 4, =, 4, 6, EOS]

    特点:
        - 字符级tokenization
        - 支持变长数字（自动padding到固定宽度）
        - 可配置操作符
        - 完整的位置语义分析
    '''

    def __init__(
        self,
        n_samples: int = 10000,
        max_val: int = 99,
        operations: List[str] = None,
        seq_len: int = 16,
        num_width: int = None,
        result_width: int = None,
        include_bos: bool = True,
        include_eos: bool = True,
        seed: int = 42,
        vocab: Vocabulary = None
    ):
        '''
        Args:
            n_samples: 样本数量
            max_val: 操作数的最大值
            operations: 操作符列表，默认 ['+']
            seq_len: 固定序列长度（自动padding）
            num_width: 操作数的固定宽度，None则自动计算
            result_width: 结果的固定宽度，None则自动计算
            include_bos: 是否包含BOS token
            include_eos: 是否包含EOS token
            seed: 随机种子
            vocab: 词表实例，None则使用全局VOCAB
        '''
        self.n_samples = n_samples
        self.max_val = max_val
        self.operations = operations or ['+']
        self.seq_len = seq_len
        self.include_bos = include_bos
        self.include_eos = include_eos
        self.seed = seed
        self.vocab = vocab or VOCAB

        # 自动计算宽度
        self.num_width = num_width or len(str(max_val))

        # 根据操作符计算结果的最大可能值
        if result_width is None:
            max_results = []
            if '+' in self.operations:
                max_results.append(max_val * 2)
            if '-' in self.operations:
                max_results.append(max_val)  # 可能为负，但这里简化处理
            if '*' in self.operations:
                max_results.append(max_val * max_val)
            if '/' in self.operations:
                max_results.append(max_val)
            max_result = max(max_results) if max_results else max_val * 2
            self.result_width = len(str(max_result))
        else:
            self.result_width = result_width

        # 计算prompt长度
        # prompt = [BOS?] + num_width + 1(op) + num_width + 1(=)
        self.prompt_length = (1 if include_bos else 0) + self.num_width + 1 + self.num_width + 1

        # 生成数据
        self.data = self._generate_data()

        # 计算位置语义
        self._position_semantics = get_position_semantics(
            self.seq_len, self.num_width, self.result_width,
            self.include_bos, self.include_eos
        )

    def _generate_data(self) -> List[Dict]:
        '''生成所有数据样本'''
        random.seed(self.seed)
        data = []

        for _ in range(self.n_samples):
            # 随机选择操作符
            op = random.choice(self.operations)

            # 随机生成操作数
            a = random.randint(0, self.max_val)
            b = random.randint(0, self.max_val)

            # 对于除法，确保不除以0且能整除
            if op == '/':
                if b == 0:
                    b = random.randint(1, self.max_val)
                # 为了简化，让a是b的倍数
                a = b * random.randint(0, self.max_val // max(b, 1))
                a = min(a, self.max_val)

            # 对于减法，确保结果非负（简化处理）
            if op == '-' and a < b:
                a, b = b, a

            try:
                prompt_tokens, answer_tokens, result = generate_expression(
                    a, b, op, self.num_width, self.result_width, self.vocab
                )
            except ValueError:
                continue  # 跳过无效表达式

            # 构建完整序列
            full_tokens = []
            if self.include_bos:
                full_tokens.append(self.vocab.bos_id)
            full_tokens.extend(prompt_tokens)
            full_tokens.extend(answer_tokens)
            if self.include_eos:
                full_tokens.append(self.vocab.eos_id)

            # Padding
            actual_len = len(full_tokens)
            if actual_len < self.seq_len:
                full_tokens.extend([self.vocab.pad_id] * (self.seq_len - actual_len))
            elif actual_len > self.seq_len:
                raise ValueError(f"序列长度 {actual_len} 超过 seq_len {self.seq_len}")

            # 存储样本
            data.append({
                'input_ids': full_tokens,
                'prompt_length': self.prompt_length,
                'answer_length': self.result_width,
                'operand_a': a,
                'operand_b': b,
                'operator': op,
                'result': result,
                'expression': f"{a}{op}{b}={result}"
            })

        return data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        '''
        获取一个样本

        Returns:
            包含以下键的字典:
            - input_ids: token ID序列 (seq_len,)
            - prompt_length: prompt长度
            - answer_length: answer长度
            - attention_mask: 注意力掩码 (1表示有效位置)
        '''
        item = self.data[idx]
        input_ids = torch.tensor(item['input_ids'], dtype=torch.long)

        # 创建attention mask (非PAD位置为1)
        attention_mask = (input_ids != self.vocab.pad_id).long()

        return {
            'input_ids': input_ids,
            'prompt_length': torch.tensor(item['prompt_length'], dtype=torch.long),
            'answer_length': torch.tensor(item['answer_length'], dtype=torch.long),
            'attention_mask': attention_mask,
        }

    def get_raw_item(self, idx: int) -> Dict:
        '''获取原始样本数据（包含字符串信息）'''
        return self.data[idx]

    def get_vocab(self) -> Dict[str, int]:
        '''返回词表字典'''
        return self.vocab.token2id.copy()

    def decode(self, token_ids: Union[List[int], torch.Tensor],
               skip_special: bool = True) -> str:
        '''
        将token序列解码为字符串

        Args:
            token_ids: token ID序列
            skip_special: 是否跳过特殊token
        '''
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        return detokenize(token_ids, self.vocab, skip_special)

    def tokenize(self, text: str) -> List[int]:
        '''将字符串转换为token序列'''
        return tokenize(text, self.vocab)

    def get_position_semantics(self) -> Dict[int, PositionSemantics]:
        '''返回位置语义映射'''
        return self._position_semantics.copy()

    def get_answer_positions(self) -> List[int]:
        '''返回answer部分的位置索引'''
        return [pos for pos, sem in self._position_semantics.items()
                if sem.role == 'result']

    def get_prompt_positions(self) -> List[int]:
        '''返回prompt部分的位置索引'''
        return [pos for pos, sem in self._position_semantics.items()
                if sem.is_prompt]

    def describe(self) -> str:
        '''返回数据集描述'''
        desc = [
            f"ArithmeticDataset 数据集描述",
            f"=" * 40,
            f"样本数量: {len(self)}",
            f"操作符: {self.operations}",
            f"操作数范围: 0 ~ {self.max_val}",
            f"操作数宽度: {self.num_width}",
            f"结果宽度: {self.result_width}",
            f"序列长度: {self.seq_len}",
            f"Prompt长度: {self.prompt_length}",
            f"词表大小: {len(self.vocab)}",
            f"",
            f"序列结构:",
        ]

        # 打印位置语义
        for pos, sem in sorted(self._position_semantics.items()):
            if pos < self.seq_len:
                desc.append(f"  位置 {pos:2d}: {sem.role:12s} (digit_idx={sem.digit_index:2d}, prompt={sem.is_prompt})")

        return '\n'.join(desc)


# ============================================================
# Collator 类
# ============================================================

class CollatorWithPadding:
    '''
    带padding的批处理collator

    支持动态padding到batch内最长序列
    '''

    def __init__(self, vocab: Vocabulary = None, padding: str = 'longest'):
        '''
        Args:
            vocab: 词表实例
            padding: padding策略，'longest'或'max_length'
        '''
        self.vocab = vocab or VOCAB
        self.padding = padding

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        '''
        将batch列表整理为tensor字典

        Args:
            batch: 样本字典列表

        Returns:
            包含 input_ids, prompt_length, answer_length, attention_mask 的字典
        '''
        # 获取各字段
        input_ids_list = [item['input_ids'] for item in batch]
        prompt_lengths = torch.stack([item['prompt_length'] for item in batch])
        answer_lengths = torch.stack([item['answer_length'] for item in batch])

        if self.padding == 'longest':
            # 找到最长序列
            max_len = max(len(ids) for ids in input_ids_list)

            # Padding
            padded_ids = []
            attention_masks = []

            for ids in input_ids_list:
                if isinstance(ids, torch.Tensor):
                    ids = ids.tolist()
                pad_len = max_len - len(ids)
                padded = ids + [self.vocab.pad_id] * pad_len
                mask = [1] * len(ids) + [0] * pad_len

                padded_ids.append(padded)
                attention_masks.append(mask)

            input_ids = torch.tensor(padded_ids, dtype=torch.long)
            attention_mask = torch.tensor(attention_masks, dtype=torch.long)
        else:
            # 假设已经是固定长度
            input_ids = torch.stack(input_ids_list)
            attention_mask = (input_ids != self.vocab.pad_id).long()

        return {
            'input_ids': input_ids,
            'prompt_length': prompt_lengths,
            'answer_length': answer_lengths,
            'attention_mask': attention_mask,
        }


# ============================================================
# 便捷函数
# ============================================================

def create_dataloaders(
    n_samples: int = 10000,
    max_val: int = 99,
    operations: List[str] = None,
    seq_len: int = 16,
    batch_size: int = 64,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    '''
    创建训练、验证、测试数据加载器

    Args:
        n_samples: 总样本数
        max_val: 操作数最大值
        operations: 操作符列表
        seq_len: 序列长度
        batch_size: 批大小
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        seed: 随机种子
        num_workers: DataLoader工作进程数

    Returns:
        (train_loader, val_loader, test_loader)
    '''
    # 计算各集合大小
    train_size = int(n_samples * train_ratio)
    val_size = int(n_samples * val_ratio)
    test_size = n_samples - train_size - val_size

    # 创建数据集
    train_dataset = ArithmeticDataset(
        n_samples=train_size, max_val=max_val, operations=operations,
        seq_len=seq_len, seed=seed
    )
    val_dataset = ArithmeticDataset(
        n_samples=val_size, max_val=max_val, operations=operations,
        seq_len=seq_len, seed=seed + 1
    )
    test_dataset = ArithmeticDataset(
        n_samples=test_size, max_val=max_val, operations=operations,
        seq_len=seq_len, seed=seed + 2
    )

    # 创建collator
    collator = CollatorWithPadding()

    # 创建DataLoader
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collator, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collator, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collator, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader


# ============================================================
# 单元测试
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("算术数据集单元测试")
    print("=" * 60)

    # 1. 测试Vocabulary
    print("\n[测试1] Vocabulary")
    print(f"  词表大小: {len(VOCAB)}")
    print(f"  PAD ID: {VOCAB.pad_id}")
    print(f"  MASK ID: {VOCAB.mask_id}")
    print(f"  数字 '5' -> {VOCAB.encode('5')}")
    print(f"  ID 8 -> '{VOCAB.decode(8)}'")

    # 2. 测试tokenize/detokenize
    print("\n[测试2] Tokenize / Detokenize")
    test_str = "12+34=46"
    tokens = tokenize(test_str)
    decoded = detokenize(tokens)
    print(f"  原始: '{test_str}'")
    print(f"  Tokens: {tokens}")
    print(f"  解码: '{decoded}'")

    # 3. 测试format_number
    print("\n[测试3] Format Number (固定宽度)")
    for num, width in [(5, 2), (42, 3), (123, 3)]:
        formatted = format_number(num, width)
        decoded = detokenize(formatted)
        print(f"  {num} (width={width}) -> {formatted} -> '{decoded}'")

    # 4. 测试数据集创建
    print("\n[测试4] ArithmeticDataset")
    dataset = ArithmeticDataset(
        n_samples=100,
        max_val=99,
        operations=['+', '-'],
        seq_len=16,
        seed=42
    )
    print(dataset.describe())

    # 5. 打印样本
    print("\n[测试5] 样本展示")
    for i in range(5):
        raw = dataset.get_raw_item(i)
        sample = dataset[i]
        decoded = dataset.decode(sample['input_ids'])
        print(f"  样本 {i}: {raw['expression']:15s} | tokens: {sample['input_ids'].tolist()[:12]}...")
        print(f"           解码: '{decoded}'")

    # 6. 测试get_vocab
    print("\n[测试6] Get Vocab")
    vocab_dict = dataset.get_vocab()
    print(f"  词表键: {list(vocab_dict.keys())[:10]}...")

    # 7. 测试位置语义
    print("\n[测试7] 位置语义")
    semantics = dataset.get_position_semantics()
    for pos in range(min(12, dataset.seq_len)):
        sem = semantics[pos]
        print(f"  位置 {pos:2d}: {sem.role:12s} | prompt={sem.is_prompt}")

    # 8. 测试Collator
    print("\n[测试8] CollatorWithPadding")
    collator = CollatorWithPadding()
    batch = [dataset[i] for i in range(4)]
    collated = collator(batch)
    print(f"  input_ids shape: {collated['input_ids'].shape}")
    print(f"  attention_mask shape: {collated['attention_mask'].shape}")

    # 9. 测试DataLoader
    print("\n[测试9] DataLoader")
    train_loader, val_loader, test_loader = create_dataloaders(
        n_samples=1000, max_val=99, operations=['+'],
        batch_size=32, seed=42
    )
    print(f"  训练集 batches: {len(train_loader)}")
    print(f"  验证集 batches: {len(val_loader)}")
    print(f"  测试集 batches: {len(test_loader)}")

    # 取一个batch测试
    batch = next(iter(train_loader))
    print(f"  Batch input_ids: {batch['input_ids'].shape}")
    print(f"  Batch attention_mask: {batch['attention_mask'].shape}")

    # 10. 测试不同操作符
    print("\n[测试10] 不同操作符")
    for op in ['+', '-', '*']:
        ds = ArithmeticDataset(n_samples=3, max_val=20, operations=[op], seq_len=16)
        for i in range(3):
            raw = ds.get_raw_item(i)
            print(f"  {op}: {raw['expression']}")

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)

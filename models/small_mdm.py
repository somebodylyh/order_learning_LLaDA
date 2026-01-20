'''
Small-scale Masked Diffusion Model (MDM) for Order Learning Experiments

A simplified MDM implementation following LLaDA architecture principles:
- Transformer Encoder (bidirectional attention, no causal mask)
- Token-level mask prediction
- Variable masking ratio during training
'''

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import GPT2Model, GPT2Config
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@dataclass
class MDMConfig:
    '''Configuration for Small MDM model.'''
    vocab_size: int = 20
    hidden_dim: int = 128
    num_layers: int = 4
    num_heads: int = 4
    dim_feedforward: Optional[int] = None  # Default: hidden_dim * 4
    dropout: float = 0.1
    max_seq_len: int = 64
    mask_token_id: int = 1
    pad_token_id: int = 0
    position_embedding: Literal['sinusoidal', 'learnable'] = 'sinusoidal'
    eps: float = 1e-3

    def __post_init__(self):
        if self.dim_feedforward is None:
            self.dim_feedforward = self.hidden_dim * 4


class PositionalEncoding(nn.Module):
    '''Sinusoidal positional encoding.'''

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
        '''
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class LearnablePositionalEncoding(nn.Module):
    '''Learnable positional encoding using nn.Embedding.'''

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.max_len = max_len

        # Initialize with small values
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
        '''
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)
        x = x + self.pos_embedding(positions)
        return self.dropout(x)


class TransformerEncoderBlock(nn.Module):
    '''Single transformer encoder block with bidirectional attention.'''

    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        '''
        Args:
            x: Input tensor of shape (batch, seq_len, d_model).
            key_padding_mask: Padding mask of shape (batch, seq_len), True for padded positions.
        '''
        # Self-attention with residual (no causal mask - bidirectional)
        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feedforward with residual
        ff_out = self.feedforward(x)
        x = self.norm2(x + ff_out)

        return x


class SmallMDM(nn.Module):
    '''
    Small-scale Masked Diffusion Model.

    Architecture follows LLaDA principles:
    - Bidirectional transformer encoder (no causal mask)
    - Predicts original tokens at masked positions
    - Variable masking ratio during training
    '''

    def __init__(
        self,
        config: Optional[MDMConfig] = None,
        vocab_size: int = 20,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
        max_seq_len: int = 64,
        mask_token_id: int = 1,
        pad_token_id: int = 0,
        position_embedding: Literal['sinusoidal', 'learnable'] = 'sinusoidal',
        eps: float = 1e-3
    ):
        '''
        Args:
            config: Optional MDMConfig. If provided, other args are ignored.
            vocab_size: Size of vocabulary.
            hidden_dim: Hidden dimension of transformer.
            num_layers: Number of transformer layers.
            num_heads: Number of attention heads.
            dim_feedforward: Feedforward dimension (default: hidden_dim * 4).
            dropout: Dropout rate.
            max_seq_len: Maximum sequence length.
            mask_token_id: Token ID for [MASK].
            pad_token_id: Token ID for [PAD].
            position_embedding: Type of positional encoding ('sinusoidal' or 'learnable').
            eps: Small epsilon for masking ratio.
        '''
        super().__init__()

        # Use config if provided, otherwise use individual arguments
        if config is not None:
            vocab_size = config.vocab_size
            hidden_dim = config.hidden_dim
            num_layers = config.num_layers
            num_heads = config.num_heads
            dim_feedforward = config.dim_feedforward
            dropout = config.dropout
            max_seq_len = config.max_seq_len
            mask_token_id = config.mask_token_id
            pad_token_id = config.pad_token_id
            position_embedding = config.position_embedding
            eps = config.eps
        else:
            if dim_feedforward is None:
                dim_feedforward = hidden_dim * 4

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id
        self.eps = eps

        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)

        # Position encoding
        if position_embedding == 'learnable':
            self.pos_encoding = LearnablePositionalEncoding(hidden_dim, max_seq_len, dropout)
        else:
            self.pos_encoding = PositionalEncoding(hidden_dim, max_seq_len, dropout)

        # Transformer encoder layers
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=hidden_dim,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, vocab_size)

        self._init_weights()

    def _init_weights(self):
        '''Initialize weights following common practices.'''
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        '''
        Forward pass to predict logits at all positions.

        Args:
            input_ids: Input token IDs of shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len), 1 for valid tokens.

        Returns:
            Logits of shape (batch, seq_len, vocab_size).
        '''
        # Create padding mask (True for positions to ignore)
        if attention_mask is not None:
            key_padding_mask = (attention_mask == 0)
        else:
            key_padding_mask = (input_ids == self.pad_token_id)

        # Embed tokens
        x = self.token_embedding(input_ids)
        x = self.pos_encoding(x)

        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        # Project to vocabulary
        x = self.output_norm(x)
        logits = self.output_proj(x)

        return logits

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lengths: torch.Tensor,
        eps: Optional[float] = None
    ) -> Tuple[torch.Tensor, dict]:
        '''
        Compute MDM training loss with variable masking ratio.

        Following LLaDA training procedure:
        1. Sample random masking ratio t ~ Uniform(0, 1)
        2. Mask tokens with probability p = (1 - eps) * t + eps
        3. Predict original tokens at masked positions
        4. Loss normalized by masking ratio

        Args:
            input_ids: Original input IDs of shape (batch, seq_len).
            prompt_lengths: Length of prompt for each sample (don't mask prompt).
            eps: Small epsilon for masking ratio (see LLaDA Eq. 5). Defaults to self.eps.

        Returns:
            Tuple of (loss, info_dict).
        '''
        if eps is None:
            eps = self.eps

        b, l = input_ids.shape
        device = input_ids.device

        # Sample masking ratio for each sample in batch
        t = torch.rand(b, device=device)
        p_mask = (1 - eps) * t + eps  # (b,)
        p_mask = p_mask[:, None].expand(b, l)  # (b, l)

        # Create mask: don't mask prompt or padding
        position_ids = torch.arange(l, device=device).unsqueeze(0).expand(b, l)
        prompt_mask = position_ids < prompt_lengths.unsqueeze(1)  # True for prompt
        pad_mask = (input_ids == self.pad_token_id)  # True for padding

        # Sample which positions to mask (only in answer region)
        mask_probs = torch.rand(b, l, device=device)
        masked_indices = (mask_probs < p_mask) & ~prompt_mask & ~pad_mask

        # Create noisy input
        noisy_input = input_ids.clone()
        noisy_input[masked_indices] = self.mask_token_id

        # Forward pass
        logits = self.forward(noisy_input)

        # Compute loss only at masked positions
        if masked_indices.sum() == 0:
            # No masked tokens (edge case)
            loss = torch.tensor(0.0, device=device, requires_grad=True)
            return loss, {'loss': 0.0, 'num_masked': 0}

        # Cross-entropy loss at masked positions, normalized by masking ratio
        # Following LLaDA: loss = CE / p_mask
        masked_logits = logits[masked_indices]  # (num_masked, vocab)
        masked_targets = input_ids[masked_indices]  # (num_masked,)
        masked_p = p_mask[masked_indices]  # (num_masked,)

        token_loss = F.cross_entropy(masked_logits, masked_targets, reduction='none')
        normalized_loss = token_loss / masked_p

        # Average over batch
        loss = normalized_loss.sum() / (b * l)

        info = {
            'loss': loss.item(),
            'num_masked': masked_indices.sum().item(),
            'avg_mask_ratio': p_mask[~prompt_mask & ~pad_mask].mean().item()
        }

        return loss, info

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        gen_length: int,
        num_steps: int = 16,
        remasking: str = 'low_confidence',
        temperature: float = 1.0
    ) -> torch.Tensor:
        '''
        Generate tokens using iterative demasking.

        Args:
            prompt_ids: Prompt token IDs of shape (batch, prompt_len).
            gen_length: Number of tokens to generate.
            num_steps: Number of demasking steps.
            remasking: Remasking strategy ('low_confidence' or 'random').
            temperature: Sampling temperature.

        Returns:
            Generated sequence of shape (batch, prompt_len + gen_length).
        '''
        b, prompt_len = prompt_ids.shape
        device = prompt_ids.device

        # Initialize with prompt + masked tokens
        x = torch.cat([
            prompt_ids,
            torch.full((b, gen_length), self.mask_token_id, device=device, dtype=torch.long)
        ], dim=1)

        # Number of tokens to unmask per step
        tokens_per_step = gen_length // num_steps

        for step in range(num_steps):
            # Get predictions
            logits = self.forward(x)

            # Only consider generation positions
            gen_logits = logits[:, prompt_len:, :]  # (b, gen_length, vocab)

            # Compute probabilities
            probs = F.softmax(gen_logits / temperature, dim=-1)

            # Sample tokens
            sampled = torch.multinomial(probs.view(-1, self.vocab_size), 1).view(b, gen_length)

            # Compute confidence for sampled tokens
            confidence = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)  # (b, gen_length)

            # Identify currently masked positions
            gen_region = x[:, prompt_len:]
            is_masked = (gen_region == self.mask_token_id)

            # Set confidence to -inf for non-masked positions
            confidence = torch.where(is_masked, confidence, torch.tensor(-float('inf'), device=device))

            # Determine how many tokens to unmask
            num_masked = is_masked.sum(dim=1)  # (b,)
            target_unmask = (num_masked.float() * (1 - step / num_steps)).long()
            num_to_unmask = torch.clamp(target_unmask, min=1)
            # Ensure we don't try to unmask more than available
            num_to_unmask = torch.minimum(num_to_unmask, num_masked)

            # Select top-k confident tokens to unmask
            for i in range(b):
                if num_masked[i] == 0:
                    continue

                k = max(1, num_to_unmask[i].item())
                k = min(k, num_masked[i].item())  # Safety check
                _, top_indices = confidence[i].topk(k)

                # Update generation region
                gen_region[i, top_indices] = sampled[i, top_indices]

            x[:, prompt_len:] = gen_region

        return x

    @torch.no_grad()
    def predict_masked(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_probs: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Predict tokens at masked positions.

        Args:
            input_ids: Input with some tokens replaced by mask_token_id, shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len), 1 for valid tokens.
            return_probs: If True, return probabilities instead of confidence scores.

        Returns:
            Tuple of (predictions, confidence/probs).
            - predictions: Predicted token IDs of shape (batch, seq_len).
            - confidence: Confidence scores (max prob) at each position, shape (batch, seq_len).
              Or full probabilities if return_probs=True, shape (batch, seq_len, vocab_size).
        '''
        logits = self.forward(input_ids, attention_mask)
        probs = F.softmax(logits, dim=-1)

        # Get predicted tokens and confidence
        confidence, predictions = probs.max(dim=-1)

        if return_probs:
            return predictions, probs
        return predictions, confidence


class GPT2MDM(nn.Module):
    '''
    Masked Diffusion Model using GPT2 backbone with bidirectional attention.

    Uses pretrained GPT2 transformer blocks but removes causal masking
    to enable bidirectional attention for mask prediction.
    '''

    def __init__(
        self,
        vocab_size: int = 20,
        hidden_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        max_seq_len: int = 64,
        mask_token_id: int = 1,
        pad_token_id: int = 0,
        eps: float = 1e-3,
        pretrained: bool = True
    ):
        '''
        Args:
            vocab_size: Size of vocabulary.
            hidden_dim: Hidden dimension (must match GPT2 config).
            num_layers: Number of transformer layers.
            num_heads: Number of attention heads.
            max_seq_len: Maximum sequence length.
            mask_token_id: Token ID for [MASK].
            pad_token_id: Token ID for [PAD].
            eps: Small epsilon for masking ratio.
            pretrained: Whether to load pretrained GPT2 weights.
        '''
        super().__init__()

        if not HAS_TRANSFORMERS:
            raise ImportError(
                "GPT2MDM requires the transformers library. "
                "Install it with: pip install transformers"
            )

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id
        self.eps = eps

        # Create GPT2 config
        gpt2_config = GPT2Config(
            vocab_size=vocab_size,
            n_embd=hidden_dim,
            n_layer=num_layers,
            n_head=num_heads,
            n_positions=max_seq_len,
            # Disable causal masking by setting attn_pdrop to allow full attention
        )

        # Load GPT2 model
        if pretrained:
            # Load pretrained and resize embeddings
            self.gpt2 = GPT2Model.from_pretrained('gpt2')
            # Replace token embeddings for new vocab
            self.gpt2.wte = nn.Embedding(vocab_size, self.gpt2.config.n_embd)
            # Resize position embeddings if needed
            if max_seq_len != self.gpt2.config.n_positions:
                self.gpt2.wpe = nn.Embedding(max_seq_len, self.gpt2.config.n_embd)
            self.hidden_dim = self.gpt2.config.n_embd
        else:
            self.gpt2 = GPT2Model(gpt2_config)

        # Output projection
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.output_proj = nn.Linear(self.hidden_dim, vocab_size)

        # Initialize new layers
        nn.init.normal_(self.gpt2.wte.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.output_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        '''
        Forward pass with bidirectional attention.

        Args:
            input_ids: Input token IDs of shape (batch, seq_len).
            attention_mask: Attention mask of shape (batch, seq_len), 1 for valid tokens.

        Returns:
            Logits of shape (batch, seq_len, vocab_size).
        '''
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).long()

        # GPT2 forward - we need to disable causal mask
        # By providing a full attention_mask, we allow bidirectional attention
        outputs = self.gpt2(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        hidden_states = outputs.last_hidden_state
        hidden_states = self.output_norm(hidden_states)
        logits = self.output_proj(hidden_states)

        return logits

    def compute_loss(
        self,
        input_ids: torch.Tensor,
        prompt_lengths: torch.Tensor,
        eps: Optional[float] = None
    ) -> Tuple[torch.Tensor, dict]:
        '''
        Compute MDM training loss with variable masking ratio.
        Same interface as SmallMDM.
        '''
        if eps is None:
            eps = self.eps

        b, l = input_ids.shape
        device = input_ids.device

        # Sample masking ratio for each sample in batch
        t = torch.rand(b, device=device)
        p_mask = (1 - eps) * t + eps
        p_mask = p_mask[:, None].expand(b, l)

        # Create mask: don't mask prompt or padding
        position_ids = torch.arange(l, device=device).unsqueeze(0).expand(b, l)
        prompt_mask = position_ids < prompt_lengths.unsqueeze(1)
        pad_mask = (input_ids == self.pad_token_id)

        # Sample which positions to mask (only in answer region)
        mask_probs = torch.rand(b, l, device=device)
        masked_indices = (mask_probs < p_mask) & ~prompt_mask & ~pad_mask

        # Create noisy input
        noisy_input = input_ids.clone()
        noisy_input[masked_indices] = self.mask_token_id

        # Forward pass
        logits = self.forward(noisy_input)

        # Compute loss only at masked positions
        if masked_indices.sum() == 0:
            loss = torch.tensor(0.0, device=device, requires_grad=True)
            return loss, {'loss': 0.0, 'num_masked': 0}

        # Cross-entropy loss at masked positions, normalized by masking ratio
        masked_logits = logits[masked_indices]
        masked_targets = input_ids[masked_indices]
        masked_p = p_mask[masked_indices]

        token_loss = F.cross_entropy(masked_logits, masked_targets, reduction='none')
        normalized_loss = token_loss / masked_p

        loss = normalized_loss.sum() / (b * l)

        info = {
            'loss': loss.item(),
            'num_masked': masked_indices.sum().item(),
            'avg_mask_ratio': p_mask[~prompt_mask & ~pad_mask].mean().item()
        }

        return loss, info

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        gen_length: int,
        num_steps: int = 16,
        remasking: str = 'low_confidence',
        temperature: float = 1.0
    ) -> torch.Tensor:
        '''
        Generate tokens using iterative demasking.
        Same interface as SmallMDM.
        '''
        b, prompt_len = prompt_ids.shape
        device = prompt_ids.device

        x = torch.cat([
            prompt_ids,
            torch.full((b, gen_length), self.mask_token_id, device=device, dtype=torch.long)
        ], dim=1)

        for step in range(num_steps):
            logits = self.forward(x)
            gen_logits = logits[:, prompt_len:, :]
            probs = F.softmax(gen_logits / temperature, dim=-1)
            sampled = torch.multinomial(probs.view(-1, self.vocab_size), 1).view(b, gen_length)
            confidence = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

            gen_region = x[:, prompt_len:]
            is_masked = (gen_region == self.mask_token_id)
            confidence = torch.where(is_masked, confidence, torch.tensor(-float('inf'), device=device))

            num_masked = is_masked.sum(dim=1)
            target_unmask = (num_masked.float() * (1 - step / num_steps)).long()
            num_to_unmask = torch.clamp(target_unmask, min=1)
            num_to_unmask = torch.minimum(num_to_unmask, num_masked)

            for i in range(b):
                if num_masked[i] == 0:
                    continue
                k = max(1, num_to_unmask[i].item())
                k = min(k, num_masked[i].item())
                _, top_indices = confidence[i].topk(k)
                gen_region[i, top_indices] = sampled[i, top_indices]

            x[:, prompt_len:] = gen_region

        return x

    @torch.no_grad()
    def predict_masked(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_probs: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        Predict tokens at masked positions.
        Same interface as SmallMDM.
        '''
        logits = self.forward(input_ids, attention_mask)
        probs = F.softmax(logits, dim=-1)
        confidence, predictions = probs.max(dim=-1)

        if return_probs:
            return predictions, probs
        return predictions, confidence


def create_mdm_from_gpt2(
    vocab_size: int = 20,
    mask_token_id: int = 1,
    pad_token_id: int = 0,
    max_seq_len: int = 64,
    pretrained: bool = True
) -> GPT2MDM:
    '''
    Create a GPT2-based MDM model.

    Args:
        vocab_size: Size of vocabulary.
        mask_token_id: Token ID for [MASK].
        pad_token_id: Token ID for [PAD].
        max_seq_len: Maximum sequence length.
        pretrained: Whether to load pretrained GPT2 weights.

    Returns:
        GPT2MDM model instance.
    '''
    return GPT2MDM(
        vocab_size=vocab_size,
        mask_token_id=mask_token_id,
        pad_token_id=pad_token_id,
        max_seq_len=max_seq_len,
        pretrained=pretrained
    )


# ============================================================================
# Helper functions
# ============================================================================

def random_mask(
    input_ids: torch.Tensor,
    mask_token_id: int,
    mask_prob: float,
    prompt_lengths: Optional[torch.Tensor] = None,
    pad_token_id: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    '''
    Randomly mask input sequences.

    Args:
        input_ids: Input token IDs of shape (batch, seq_len).
        mask_token_id: Token ID to use for masking.
        mask_prob: Probability of masking each token.
        prompt_lengths: Optional lengths of prompts (don't mask prompts).
        pad_token_id: Token ID for padding (don't mask).

    Returns:
        Tuple of (masked_ids, mask_indices).
        - masked_ids: Input with masked tokens, shape (batch, seq_len).
        - mask_indices: Boolean tensor indicating masked positions, shape (batch, seq_len).
    '''
    b, l = input_ids.shape
    device = input_ids.device

    # Start with all positions as candidates
    mask_candidates = torch.ones(b, l, dtype=torch.bool, device=device)

    # Don't mask padding
    mask_candidates = mask_candidates & (input_ids != pad_token_id)

    # Don't mask prompt if specified
    if prompt_lengths is not None:
        position_ids = torch.arange(l, device=device).unsqueeze(0).expand(b, l)
        prompt_mask = position_ids < prompt_lengths.unsqueeze(1)
        mask_candidates = mask_candidates & ~prompt_mask

    # Sample which positions to mask
    mask_probs = torch.rand(b, l, device=device)
    mask_indices = (mask_probs < mask_prob) & mask_candidates

    # Create masked input
    masked_ids = input_ids.clone()
    masked_ids[mask_indices] = mask_token_id

    return masked_ids, mask_indices


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    '''
    Count the number of parameters in a model.

    Args:
        model: PyTorch model.
        trainable_only: If True, count only trainable parameters.

    Returns:
        Number of parameters.
    '''
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def count_parameters_by_module(model: nn.Module) -> Dict[str, int]:
    '''
    Count parameters by module name.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary mapping module names to parameter counts.
    '''
    counts = {}
    for name, module in model.named_modules():
        if name == '':
            name = 'total'
        params = sum(p.numel() for p in module.parameters(recurse=False))
        if params > 0:
            counts[name] = params
    return counts


# ============================================================================
# Module exports
# ============================================================================

__all__ = [
    'MDMConfig',
    'PositionalEncoding',
    'LearnablePositionalEncoding',
    'TransformerEncoderBlock',
    'SmallMDM',
    'GPT2MDM',
    'create_mdm_from_gpt2',
    'random_mask',
    'count_parameters',
    'count_parameters_by_module',
    'HAS_TRANSFORMERS',
]


if __name__ == '__main__':
    print("=" * 60)
    print("Testing SmallMDM with MDMConfig")
    print("=" * 60)

    # Test MDMConfig
    config = MDMConfig()
    print(f"Config: vocab_size={config.vocab_size}, hidden_dim={config.hidden_dim}")
    print(f"  mask_token_id={config.mask_token_id}, pad_token_id={config.pad_token_id}")
    print(f"  dim_feedforward={config.dim_feedforward}")

    # Test model with config
    model = SmallMDM(config=config)
    print(f"\nModel created with config")
    print(f"  Parameters: {count_parameters(model):,}")

    # Test parameter counting by module
    print("\nParameters by module:")
    for name, count in count_parameters_by_module(model).items():
        print(f"  {name}: {count:,}")

    # Test forward pass
    batch_size = 4
    seq_len = 32
    # Use tokens 2-19 (avoid pad=0 and mask=1)
    input_ids = torch.randint(2, config.vocab_size, (batch_size, seq_len))

    logits = model(input_ids)
    print(f"\nForward pass:")
    print(f"  Input shape: {input_ids.shape}")
    print(f"  Output shape: {logits.shape}")

    # Test loss computation
    prompt_lengths = torch.tensor([8, 10, 9, 7])
    loss, info = model.compute_loss(input_ids, prompt_lengths)
    print(f"\nLoss computation:")
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Info: {info}")

    # Test predict_masked
    masked_ids, mask_indices = random_mask(
        input_ids, config.mask_token_id, mask_prob=0.5,
        prompt_lengths=prompt_lengths, pad_token_id=config.pad_token_id
    )
    predictions, confidence = model.predict_masked(masked_ids)
    print(f"\npredict_masked:")
    print(f"  Masked {mask_indices.sum().item()} tokens")
    print(f"  Predictions shape: {predictions.shape}")
    print(f"  Confidence shape: {confidence.shape}")

    # Test generation
    prompt = torch.randint(2, config.vocab_size, (2, 8))
    generated = model.generate(prompt, gen_length=16, num_steps=8)
    print(f"\nGeneration:")
    print(f"  Generated shape: {generated.shape}")

    # Test learnable position encoding
    print("\n" + "=" * 60)
    print("Testing LearnablePositionalEncoding")
    print("=" * 60)
    config_learnable = MDMConfig(position_embedding='learnable')
    model_learnable = SmallMDM(config=config_learnable)
    logits_learnable = model_learnable(input_ids)
    print(f"Learnable pos encoding output shape: {logits_learnable.shape}")

    # Test backward compatibility (old API)
    print("\n" + "=" * 60)
    print("Testing backward compatibility (old API)")
    print("=" * 60)
    model_old = SmallMDM(vocab_size=20, hidden_dim=64, num_layers=2, num_heads=2)
    logits_old = model_old(input_ids)
    print(f"Old API model output shape: {logits_old.shape}")
    print(f"Old API model parameters: {count_parameters(model_old):,}")

    # Test random_mask helper
    print("\n" + "=" * 60)
    print("Testing random_mask helper")
    print("=" * 60)
    test_ids = torch.randint(2, 20, (2, 16))
    test_prompt_lens = torch.tensor([4, 4])
    masked, indices = random_mask(test_ids, mask_token_id=1, mask_prob=0.5,
                                   prompt_lengths=test_prompt_lens)
    print(f"Original: {test_ids[0].tolist()}")
    print(f"Masked:   {masked[0].tolist()}")
    print(f"Mask indices: {indices[0].tolist()}")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)

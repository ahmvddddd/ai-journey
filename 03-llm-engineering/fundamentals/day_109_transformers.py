import math
import torch
import torch.nn as nn


class CausalSelfAttentionBlock(nn.Module):
    """Multi-head masked self-attention with residual connection and Pre-LayerNorm."""

    def __init__(self, d_model: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, d_model)
        bsz, seq_len, _ = x.shape
        h = self.norm(x)

        qkv = self.qkv_proj(h)
        qkv = qkv.view(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each: (B, num_heads, T, head_dim)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask: prevent position i from attending to future position j > i
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)

        ctx = torch.matmul(weights, v)  # (B, num_heads, T, head_dim)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.resid_drop(self.out_proj(ctx))
        return x + out


class FeedForwardBlock(nn.Module):
    """Position-wise MLP with residual connection and Pre-LayerNorm."""

    def __init__(self, d_model: int = 64, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden_dim = d_model * expansion
        self.norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class TransformerBlock(nn.Module):
    """One Pre-Norm Transformer block combining causal self-attention and FFN."""

    def __init__(self, d_model: int = 64, num_heads: int = 4, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = CausalSelfAttentionBlock(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn = FeedForwardBlock(d_model=d_model, expansion=expansion, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x)
        return self.ffn(x)


class MiniTransformerLM(nn.Module):
    """Compact causal Transformer language model producing logits of shape (B, T, vocab_size)."""

    def __init__(
        self,
        vocab_size: int = 256,
        max_seq_len: int = 128,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model=d_model, num_heads=num_heads, expansion=4, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids shape: (B, T)
        bsz, seq_len = token_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length ({seq_len}) exceeds max_seq_len ({self.max_seq_len}).")

        positions = torch.arange(0, seq_len, device=token_ids.device, dtype=torch.long).unsqueeze(0)
        x = self.drop(self.tok_emb(token_ids) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        return self.lm_head(x)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MiniTransformerLM(
        vocab_size=256,
        max_seq_len=64,
        d_model=64,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
    ).to(device)

    sample_ids = torch.randint(0, 256, size=(4, 16), dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(sample_ids)

    print("--- Day 109: Transformer Architecture ---")
    print(f"Device:             {device}")
    print(f"Input token_ids:    {tuple(sample_ids.shape)}")
    print(f"Output logits:      {tuple(logits.shape)} -> (batch, seq_len, vocab_size)")
    print(f"Trainable params:   {count_trainable_params(model):,}")
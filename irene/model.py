import math
import torch
import torch.nn as nn

from typing import Optional, Tuple
from einops import rearrange, einsum


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device = None, dtype=None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        std = math.sqrt(2 / (self.in_features + self.out_features))
        nn.init.trunc_normal_(self.weight, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, '... d_in, d_out d_in -> ... d_out')


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device = None, dtype=None) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device = None, dtype=None) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def RMS(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        x = x / self.RMS(x) * self.g
        return x.to(in_dtype)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: Optional[int] = None, device=None, dtype=None) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff if d_ff else int(8 / 3 * d_model)
        self.w1 = Linear(d_model, self.d_ff, device=device, dtype=dtype)
        self.w2 = Linear(self.d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, self.d_ff, device=device, dtype=dtype)

    def silu(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.silu(self.w1(x)) * self.w3(x))


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None) -> None:
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        freqs_cis = self.precompute_freqs_cis()
        self.register_buffer('freqs_cis', freqs_cis, persistent=False)

    def precompute_freqs_cis(self):
        freqs = 1.0 / (self.theta ** (torch.arange(0, self.d_k, 2)[:(self.d_k // 2)].float() / self.d_k))
        if self.device is not None:
            freqs = freqs.to(self.device)
        t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t, freqs)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        return freqs_cis

    def reshape_for_broadcast(self, freqs_cis: torch.Tensor, x: torch.Tensor):
        assert freqs_cis.shape == (x.shape[-2], x.shape[-1])
        shape = [d if i == x.ndim - 2 or i == x.ndim - 1 else 1 for i, d in enumerate(x.shape)]
        return freqs_cis.view(*shape)

    def apply_rotary_emb(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
        k = torch.view_as_complex(k.float().reshape(*q.shape[:-1], -1, 2))
        freqs_cis = self.reshape_for_broadcast(self.freqs_cis, q)
        q = torch.view_as_real(q * freqs_cis).flatten(3)
        k = torch.view_as_real(k * freqs_cis).flatten(3)
        return q, k


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_max = torch.max(x, dim=dim, keepdim=True)[0]
    x_shifted = x - x_max
    exp_x = torch.exp(x_shifted)
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)
    return exp_x / sum_exp


def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    d_k = query.size(-1)
    scores = einsum(query, key, '... s d, ... t d -> ... s t') / math.sqrt(d_k)
    if mask is not None:
        mask_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, mask_value)
    probs = softmax(scores, dim=-1)
    output = einsum(probs, value, '... s t, ... t d -> ... s d')
    return output


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, theta: float, max_seq_len: int, device=None, dtype=None) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.head_dim = self.d_model // self.num_heads
        self.rope = RoPE(self.theta, self.head_dim, self.max_seq_len, device)
        self.wq = Linear(self.d_model, self.num_heads * self.head_dim, device=device, dtype=dtype)
        self.wk = Linear(self.d_model, self.num_heads * self.head_dim, device=device, dtype=dtype)
        self.wv = Linear(self.d_model, self.num_heads * self.head_dim, device=device, dtype=dtype)
        self.wo = Linear(self.num_heads * self.head_dim, self.d_model, device=device, dtype=dtype)

        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer('causal_mask', causal_mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seqlen = x.size(1)
        q = rearrange(self.wq(x), 'b s (h hd) -> b h s hd', h = self.num_heads)
        k = rearrange(self.wk(x), 'b s (h hd) -> b h s hd', h = self.num_heads)
        v = rearrange(self.wv(x), 'b s (h hd) -> b h s hd', h = self.num_heads)
        q, k = self.rope.apply_rotary_emb(q, k)

        mask = self.causal_mask[:seqlen, :seqlen].unsqueeze(0).unsqueeze(0)

        heads = scaled_dot_product_attention(q, k, v, mask=mask)
        heads = rearrange(heads, 'b h s hd -> b s (h hd)')
        output = self.wo(heads)
        return output


class ModelBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int, device=None, dtype=None) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.d_ff = d_ff

        self.rms = RMSNorm(self.d_model, device=device, dtype=dtype)
        self.mha = MultiHeadAttention(self.d_model, self.num_heads, self.theta, self.max_seq_len, device=device, dtype=dtype)
        self.ffn = PositionwiseFeedForward(self.d_model, self.d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mha(self.rms(x))
        x = x + self.ffn(self.rms(x))
        return x


class Model(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int, num_layers: int, vocab_size: int, device: torch.device=None) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.theta = theta
        self.max_seq_len = max_seq_len
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.device = device
        
        self.embedding = Embedding(self.vocab_size, self.d_model, device=self.device)
        self.layers = nn.ModuleList([
            ModelBlock(self.d_model, self.num_heads, self.d_ff, self.theta, self.max_seq_len, device=self.device)
            for _ in range(self.num_layers)
        ])
        self.lm_head = Linear(self.d_model, self.vocab_size, device=self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)

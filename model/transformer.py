"""MiniMindMythos TransformerBlock - OpenMythos 原版"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


def precompute_rope_freqs(dim: int, max_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    positions = torch.arange(max_len)
    angles = positions.unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    rotated = torch.view_as_real(x_complex * freqs_cis.unsqueeze(0).unsqueeze(2)).flatten(-2)
    return rotated.type_as(x)


class GroupedQueryAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
    
    def forward(self, x, freqs_cis, mask=None, kv_cache=None, cache_key="default"):
        """OpenMythos 原版：kv_cache in-place mutated"""
        B, T, D = x.shape
        
        # Q: (B, T, n_heads, head_dim)
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        
        # K, V: (B, T, n_kv_heads, head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)
        
        # Apply RoPE
        q = apply_rope(q, freqs_cis[:T])
        k = apply_rope(k, freqs_cis[:T])
        
        # KV Cache
        S = T  # 总序列长度
        if kv_cache and cache_key in kv_cache:
            cached_k = kv_cache[cache_key]["k"]
            cached_v = kv_cache[cache_key]["v"]
            k = torch.cat([cached_k, k], dim=1)
            v = torch.cat([cached_v, v], dim=1)
            S = k.shape[1]  # 更新 S
        
        # In-place mutation
        if kv_cache is not None:
            kv_cache[cache_key] = {"k": k.detach(), "v": v.detach()}
        
        # Repeat for GQA: (B, S, n_heads, head_dim)
        k = k.repeat_interleave(self.n_rep, dim=2)
        v = v.repeat_interleave(self.n_rep, dim=2)
        
        # Transpose for einsum: (B, n_heads, T/S, head_dim)
        q = q.transpose(1, 2)  # (B, n_heads, T, head_dim)
        k = k.transpose(1, 2)  # (B, n_heads, S, head_dim)
        v = v.transpose(1, 2)  # (B, n_heads, S, head_dim)
        
        # Attention: (B, n_heads, T, S)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.einsum('bhtd,bhsd->bhts', q, k) * scale
        
        # Causal mask - 简化版本
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Output: (B, n_heads, T, head_dim)
        out = torch.einsum('bhts,bhsd->bhtd', attn, v)
        
        # Reshape: (B, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out)


class Expert(nn.Module):
    def __init__(self, dim: int, expert_dim: int):
        super().__init__()
        self.gate = nn.Linear(dim, expert_dim, bias=False)
        self.up = nn.Linear(dim, expert_dim, bias=False)
        self.down = nn.Linear(expert_dim, dim, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEFFN(nn.Module):
    def __init__(self, dim: int, n_experts: int, n_shared: int, 
                 topk: int, expert_dim: int, dropout: float = 0.0):
        super().__init__()
        self.n_experts = n_experts
        self.n_shared = n_shared
        self.topk = topk
        self.routed_experts = nn.ModuleList([
            Expert(dim, expert_dim) for _ in range(n_experts)
        ])
        self.shared_experts = nn.ModuleList([
            Expert(dim, expert_dim * topk) for _ in range(n_shared)
        ])
        self.router = nn.Linear(dim, n_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_experts))
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.view(-1, D)
        logits = self.router(flat) + self.router_bias
        scores = F.softmax(logits, dim=-1)
        _, topk_idx = logits.topk(self.topk, dim=-1)
        topk_scores = scores.gather(-1, topk_idx)
        topk_scores = topk_scores / topk_scores.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(flat)
        for i in range(self.topk):
            expert_ids = topk_idx[:, i]
            token_scores = topk_scores[:, i].unsqueeze(-1)
            for eid in range(self.n_experts):
                mask = expert_ids == eid
                if mask.any():
                    out[mask] += token_scores[mask] * self.routed_experts[eid](flat[mask])
        for shared in self.shared_experts:
            out = out + shared(flat)
        return self.dropout(out).view(B, T, D)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int,
                 expert_dim: int, dropout: float = 0.0, use_moe: bool = False,
                 n_experts: int = 8, n_shared: int = 2, topk: int = 2):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_heads, n_kv_heads, dropout)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = MoEFFN(dim, n_experts, n_shared, topk, expert_dim, dropout) if use_moe \
                    else Expert(dim, expert_dim)
        self.resid_drop = nn.Dropout(dropout)
    
    def forward(self, x, freqs_cis, mask=None, kv_cache=None, cache_key="default") -> torch.Tensor:
        x = x + self.resid_drop(self.attn(self.attn_norm(x), freqs_cis, mask, kv_cache, cache_key))
        x = x + self.resid_drop(self.ffn(self.ffn_norm(x)))
        return x

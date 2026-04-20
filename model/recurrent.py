"""MiniMindMythos Recurrent Block - OpenMythos 原版"""
import torch
import torch.nn as nn
from typing import Optional
from .transformer import TransformerBlock, RMSNorm
from .injection import LTIInjection


class ACTHalting(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.halt = nn.Linear(dim, 1)
    
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.halt(h)).squeeze(-1)


def loop_index_embedding(h: torch.Tensor, loop_t: int, loop_dim: int, theta: float = 10000.0):
    """OpenMythos 原版"""
    freqs = 1.0 / (theta ** (torch.arange(0, loop_dim, 2, device=h.device, dtype=h.dtype) / loop_dim))
    angles = loop_t * freqs
    emb = torch.cat([angles.sin(), angles.cos()], dim=-1)[:loop_dim]
    emb_full = torch.zeros(h.shape[-1], device=h.device, dtype=h.dtype)
    emb_full[:loop_dim] = emb
    return h + emb_full.unsqueeze(0).unsqueeze(0)


class LoRAAdapter(nn.Module):
    def __init__(self, dim: int, rank: int, max_loops: int):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.B = nn.Parameter(torch.randn(rank, dim) * 0.02)
        self.scale = nn.Embedding(max_loops, rank)
    
    def forward(self, x: torch.Tensor, loop_t: int) -> torch.Tensor:
        max_t = self.scale.num_embeddings - 1
        t_idx = min(loop_t, max_t)
        s = self.scale(torch.tensor(t_idx, device=x.device))
        return (self.down(x) * s) @ self.B


class RecurrentBlock(nn.Module):
    """OpenMythos 原版"""
    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.loop_dim = config.dim // 8
        self.block = TransformerBlock(config.dim, config.n_heads, config.n_kv_heads,
                                       config.expert_dim, config.dropout, True,
                                       config.n_experts, config.n_shared_experts, config.n_experts_per_tok)
        self.injection = LTIInjection(config.dim)
        self.act = ACTHalting(config.dim)
        self.lora = LoRAAdapter(config.dim, config.lora_rank, config.max_loop_iters)
        self.norm = RMSNorm(config.dim)
    
    def forward(self, h, e, freqs_cis, mask, n_loops=None, kv_cache=None, enable_act=True):
        """OpenMythos 原版 ACT forward"""
        n_loops = n_loops or self.cfg.max_loop_iters
        B, T, D = h.shape
        halted = torch.zeros(B, T, device=h.device, dtype=torch.bool)
        cumulative_p = torch.zeros(B, T, device=h.device)
        h_out = torch.zeros_like(h)
        for t in range(n_loops):
            h_loop = loop_index_embedding(h, t, self.loop_dim)
            combined = self.norm(h_loop + e)
            cache_key = f"recurrent_loop_{t}"
            trans_out = self.block(combined, freqs_cis, None, kv_cache, cache_key)  # 不传 mask
            trans_out = trans_out + self.lora(trans_out, t)
            h = self.injection(h, e, trans_out)
            p = self.act(h)
            still_running = ~halted
            remainder = (1.0 - cumulative_p).clamp(min=0)
            weight = torch.where(cumulative_p + p >= self.cfg.act_threshold, remainder, p)
            weight = weight * still_running.float()
            h_out = h_out + weight.unsqueeze(-1) * h
            cumulative_p = cumulative_p + p * still_running.float()
            halted = halted | (cumulative_p >= self.cfg.act_threshold)
            if halted.all() and kv_cache is None:
                break
        halt_info = {'halted_ratio': halted.float().mean().item(), 'avg_cumulative_p': cumulative_p.mean().item()}
        return h_out, t + 1, halt_info
    
    def get_A(self):
        return self.injection.get_A()
    
    def get_spectral_radius(self):
        return self.injection.get_spectral_radius()
    
    def check_stability(self):
        return self.injection.check_stability()

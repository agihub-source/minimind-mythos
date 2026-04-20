"""MiniMindMythos - OpenMythos 原版"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from .config import MiniMindMythosConfig
from .transformer import TransformerBlock, RMSNorm
from .recurrent import RecurrentBlock


def precompute_freqs_cis(dim: int, max_len: int, theta: float) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    positions = torch.arange(max_len)
    angles = positions.unsqueeze(1) * freqs.unsqueeze(0)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)
    return freqs_cis


class MiniMindMythos(nn.Module):
    def __init__(self, config: MiniMindMythosConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        freqs_cis = precompute_freqs_cis(config.dim // config.n_heads, config.max_seq_len, config.rope_theta)
        self.register_buffer("freqs_cis", freqs_cis)
        # Prelude layers (dense FFN)
        self.prelude_layers = nn.ModuleList([
            TransformerBlock(
                dim=config.dim,
                n_heads=config.n_heads,
                n_kv_heads=config.n_kv_heads,
                expert_dim=config.dim * 4 // 3,
                dropout=config.dropout,
                use_moe=False,
            ) for _ in range(config.prelude_layers)
        ])
        self.prelude_norm = RMSNorm(config.dim)
        # Recurrent block (MoE)
        self.recurrent = RecurrentBlock(config)
        # Coda layers (dense FFN)
        self.coda_layers = nn.ModuleList([
            TransformerBlock(
                dim=config.dim,
                n_heads=config.n_heads,
                n_kv_heads=config.n_kv_heads,
                expert_dim=config.dim * 4 // 3,
                dropout=config.dropout,
                use_moe=False,
            ) for _ in range(config.coda_layers)
        ])
        self.coda_norm = RMSNorm(config.dim)
        # Output head (tied weights)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.head.weight = self.embed.weight
        self._init_weights()
    
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
    
    def forward(self, input_ids, n_loops=None, kv_cache=None, enable_act=True):
        B, T = input_ids.shape
        x = self.embed(input_ids)
        freqs_cis = self.freqs_cis[:T]
        # Prelude - 不传 mask（简化方案）
        for i, layer in enumerate(self.prelude_layers):
            x = layer(x, freqs_cis, None, kv_cache, f'prelude_{i}')
        e = self.prelude_norm(x)
        # Recurrent - returns h, loops, halt_info
        h, actual_loops, halt_info = self.recurrent(x, e, freqs_cis, None, n_loops, kv_cache, enable_act)
        # Coda
        for i, layer in enumerate(self.coda_layers):
            h = layer(h, freqs_cis, None, kv_cache, f'coda_{i}')
        h = self.coda_norm(h)
        logits = self.head(h)
        info = {
            'loops': actual_loops,
            'spectral_radius': self.recurrent.get_spectral_radius(),
            'halted_ratio': halt_info.get('halted_ratio', 0.0),
            'is_stable': self.recurrent.check_stability(),
        }
        return logits, info
    
    def generate(self, input_ids, max_new_tokens=64, n_loops=8, temperature=1.0, top_k=50, enable_act=True):
        kv_cache = {}
        total_loops = []
        logits, info = self.forward(input_ids, n_loops=n_loops, kv_cache=kv_cache, enable_act=enable_act)
        total_loops.append(info['loops'])
        next_logits = logits[:, -1, :] / temperature
        if top_k > 0:
            top_k_logits, top_k_ids = torch.topk(next_logits, top_k)
            probs = F.softmax(top_k_logits, dim=-1)
            next_token = top_k_ids.gather(-1, torch.multinomial(probs, 1))
        else:
            next_token = torch.multinomial(F.softmax(next_logits, dim=-1), 1)
        generated = torch.cat([input_ids, next_token], dim=-1)
        for _ in range(1, max_new_tokens):
            logits, info = self.forward(generated[:, -1:], n_loops=n_loops, kv_cache=kv_cache, enable_act=enable_act)
            total_loops.append(info['loops'])
            next_logits = logits[:, -1, :] / temperature
            if top_k > 0:
                top_k_logits, top_k_ids = torch.topk(next_logits, top_k)
                probs = F.softmax(top_k_logits, dim=-1)
                next_token = top_k_ids.gather(-1, torch.multinomial(probs, 1))
            else:
                next_token = torch.multinomial(F.softmax(next_logits, dim=-1), 1)
            generated = torch.cat([generated, next_token], dim=-1)
        return generated, {
            'avg_loops': sum(total_loops) / len(total_loops),
            'spectral_radius': self.recurrent.get_spectral_radius(),
        }
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())


def load_model(config=None):
    if config is None:
        config = MiniMindMythosConfig()
    return MiniMindMythos(config)

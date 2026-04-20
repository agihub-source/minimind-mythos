"""
MiniMindMythos 配置类
融合 MiniMind-3 + OpenMythos 架构

完全匹配 OpenMythos 的参数
"""
from dataclasses import dataclass


@dataclass
class MiniMindMythosConfig:
    """
    MiniMindMythos 模型配置
    
    完全匹配 OpenMythos 的 MythosConfig
    """
    # Core
    vocab_size: int = 6400  # MiniMind tokenizer
    dim: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4  # GQA
    max_seq_len: int = 512
    
    # Recurrent-Depth Transformer
    max_loop_iters: int = 16
    prelude_layers: int = 2
    coda_layers: int = 2
    
    # MoE FFN
    n_experts: int = 8
    n_shared_experts: int = 2
    n_experts_per_tok: int = 2
    expert_dim: int = None
    
    # ACT Halting
    act_threshold: float = 0.99
    
    # RoPE (OpenMythos 原版使用 500000.0)
    rope_theta: float = 500000.0  # 重要修正！
    
    # LoRA Adapter
    lora_rank: int = 16
    
    # Dropout
    dropout: float = 0.0
    
    def __post_init__(self):
        """验证并自动计算"""
        assert self.dim % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        
        if self.expert_dim is None:
            self.expert_dim = self.dim // (self.n_experts // self.n_experts_per_tok)


def minimind_mythos_small():
    """小型版本"""
    return MiniMindMythosConfig(
        dim=256,
        n_heads=4,
        n_kv_heads=2,
        max_loop_iters=8,
        prelude_layers=1,
        coda_layers=1,
        n_experts=4,
        n_shared_experts=1,
    )


def minimind_mythos_base():
    """标准版本"""
    return MiniMindMythosConfig()


def minimind_mythos_large():
    """大型版本"""
    return MiniMindMythosConfig(
        dim=768,
        n_heads=12,
        n_kv_heads=6,
        max_loop_iters=32,
        prelude_layers=4,
        coda_layers=4,
        n_experts=16,
    )

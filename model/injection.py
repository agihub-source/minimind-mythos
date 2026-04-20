"""MiniMindMythos LTI Injection - OpenMythos 原版"""
import torch
import torch.nn as nn


class LTIInjection(nn.Module):
    """OpenMythos 原版"""
    def __init__(self, dim: int):
        super().__init__()
        self.log_A = nn.Parameter(torch.zeros(dim))
        self.log_dt = nn.Parameter(torch.zeros(1))
        self.B = nn.Parameter(torch.ones(dim) * 0.1)
    
    def get_A(self) -> torch.Tensor:
        return torch.exp(-torch.exp((self.log_dt + self.log_A).clamp(-20, 20)))
    
    def forward(self, h: torch.Tensor, e: torch.Tensor, transformer_out: torch.Tensor):
        A = self.get_A()
        return A * h + self.B * e + transformer_out
    
    def get_spectral_radius(self):
        return self.get_A().max().item()
    
    def check_stability(self):
        return self.get_spectral_radius() < 0.99

"""
MiniMindMythos 使用示例
"""
import torch
from model import MiniMindMythos, MiniMindMythosConfig, minimind_mythos_small


def test_basic_forward():
    """测试基本前向传播"""
    print("=== 测试基本前向传播 ===")
    
    config = minimind_mythos_small()
    model = MiniMindMythos(config)
    
    print(f"模型参数: {model.get_num_params():,}")
    
    # 测试输入
    input_ids = torch.randint(0, config.vocab_size, (2, 16))
    
    # Forward
    logits, info, _ = model(input_ids, n_loops=4)
    
    print(f"输入形状: {input_ids.shape}")
    print(f"输出形状: {logits.shape}")
    print(f"实际循环次数: {info['loops']}")
    print(f"Spectral radius ρ(A): {info['spectral_radius']:.4f}")
    print(f"稳定性: {info['is_stable']}")
    
    return model, info


def test_generation():
    """测试生成"""
    print("\n=== 测试生成 ===")
    
    config = minimind_mythos_small()
    model = MiniMindMythos(config)
    
    # 输入
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    
    # Generate
    generated, info = model.generate(
        input_ids, 
        max_new_tokens=16,
        n_loops=4,
        temperature=0.8,
        enable_act=False
    )
    
    print(f"生成形状: {generated.shape}")
    print(f"平均循环次数: {info['avg_loops']}")
    print(f"Spectral radius: {info['spectral_radius']:.4f}")


def test_act_halting():
    """测试 ACT Halting"""
    print("\n=== 测试 ACT Halting ===")
    
    config = minimind_mythos_small()
    model = MiniMindMythos(config)
    
    input_ids = torch.randint(0, config.vocab_size, (1, 8))
    
    # 启用 ACT
    logits, info, _ = model(input_ids, n_loops=8, enable_act=True)
    
    print(f"最大循环次数: 8")
    print(f"实际循环次数: {info['loops']}")
    print(f"停止概率历史: {info['halt_probs']}")


def test_spectral_radius():
    """测试 Spectral Radius"""
    print("\n=== 测试 Spectral Radius ===")
    
    config = minimind_mythos_small()
    model = MiniMindMythos(config)
    
    rho_A = model.recurrent.get_spectral_radius()
    is_stable = model.recurrent.check_stability()
    
    print(f"Spectral radius ρ(A): {rho_A:.6f}")
    print(f"稳定性约束: ρ(A) < 0.99")
    print(f"是否稳定: {is_stable}")


def test_different_sizes():
    """测试不同大小配置"""
    print("\n=== 测试不同大小配置 ===")
    
    configs = {
        'small': minimind_mythos_small(),
        'base': minimind_mythos_base(),
        'large': minimind_mythos_large(),
    }
    
    for name, config in configs.items():
        model = MiniMindMythos(config)
        params = model.get_num_params()
        print(f"{name}: {params:,} 参数, max_loops={config.max_loop_iters}")


if __name__ == "__main__":
    test_basic_forward()
    test_generation()
    test_act_halting()
    test_spectral_radius()
    test_different_sizes()
    
    print("\n✅ 所有测试完成！")

"""
MiniMindMythos 预训练脚本
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import MiniMindMythos, minimind_mythos_base
from .dataset import TextDataset, SimpleTokenizer


def train_pretrain(
    data_path: str = "dataset/pretrain_t2t_mini.jsonl",
    output_dir: str = "out",
    epochs: int = 3,
    batch_size: int = 4,
    max_length: int = 512,
    learning_rate: float = 1e-4,
    warmup_steps: int = 100,
    n_loops: int = 4,
    device: str = "cuda",
):
    """
    预训练 MiniMindMythos
    
    Args:
        data_path: 数据文件路径
        output_dir: 输出目录
        epochs: 训练轮数
        batch_size: 批大小
        max_length: 最大序列长度
        learning_rate: 学习率
        warmup_steps: warmup 步数
        n_loops: 循环次数（固定）
        device: 设备
    """
    print("=== MiniMindMythos 预训练 ===")
    
    # 设备
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    
    # 模型
    config = minimind_mythos_base()
    model = MiniMindMythos(config).to(device)
    print(f"模型参数: {model.get_num_params():,}")
    
    # 检查稳定性
    rho_A = model.recurrent.get_spectral_radius()
    print(f"Spectral radius ρ(A): {rho_A:.6f}")
    if not model.recurrent.check_stability():
        print("⚠️ 模型不稳定！调整 spectral_radius_limit")
    
    # Tokenizer
    tokenizer = SimpleTokenizer(config.vocab_size)
    
    # 数据集
    dataset = TextDataset(data_path, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(loader) * epochs)
    
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 训练
    global_step = 0
    total_loss = 0
    
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        
        for batch_idx, (input_ids, target_ids) in enumerate(loader):
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            
            # Forward
            logits, info = model(input_ids, n_loops=n_loops, enable_act=False)
            
            # Loss
            loss = criterion(logits.view(-1, config.vocab_size), target_ids.view(-1))
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            # Warmup
            if global_step < warmup_steps:
                lr_scale = global_step / warmup_steps
                for param_group in optimizer.param_groups:
                    param_group['lr'] = learning_rate * lr_scale
            else:
                scheduler.step()
            
            # 统计
            total_loss += loss.item()
            global_step += 1
            
            if batch_idx % 100 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Step {global_step}: loss={avg_loss:.4f}, lr={current_lr:.6f}, loops={info['loops']}")
        
        # 保存检查点
        checkpoint_path = os.path.join(output_dir, f"pretrain_epoch{epoch + 1}.pth")
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'config': config,
        }, checkpoint_path)
        print(f"  保存检查点: {checkpoint_path}")
    
    # 最终保存
    final_path = os.path.join(output_dir, "pretrain_final.pth")
    torch.save({
        'model': model.state_dict(),
        'config': config,
    }, final_path)
    print(f"\n✅ 训练完成，保存: {final_path}")
    
    return model


if __name__ == "__main__":
    # 测试训练（需要创建模拟数据）
    print("创建模拟数据...")
    
    # 创建测试数据
    os.makedirs("dataset", exist_ok=True)
    with open("dataset/pretrain_t2t_mini.jsonl", 'w') as f:
        for i in range(100):
            f.write(json.dumps({"text": f"这是第{i}条测试数据，用于预训练。"}) + "\n")
    
    import json
    
    train_pretrain(
        data_path="dataset/pretrain_t2t_mini.jsonl",
        epochs=1,
        batch_size=2,
        n_loops=2,
    )

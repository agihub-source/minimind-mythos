"""
MiniMindMythos SFT 训练脚本
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import MiniMindMythos, minimind_mythos_base
from .dataset import SFTDataset, SimpleTokenizer


def train_sft(
    data_path: str = "dataset/sft_t2t_mini.jsonl",
    pretrain_path: str = "out/pretrain_final.pth",
    output_dir: str = "out",
    epochs: int = 5,
    batch_size: int = 4,
    max_length: int = 512,
    learning_rate: float = 5e-5,
    n_loops: int = 8,
    enable_act: bool = True,
    device: str = "cuda",
):
    """
    SFT 训练 MiniMindMythos
    
    Args:
        data_path: SFT 数据路径
        pretrain_path: 预训练权重路径
        output_dir: 输出目录
        epochs: 训练轮数
        batch_size: 批大小
        max_length: 最大序列长度
        learning_rate: 学习率
        n_loops: 循环次数
        enable_act: 是否启用 ACT Halting
        device: 设备
    """
    print("=== MiniMindMythos SFT 训练 ===")
    
    # 设备
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    
    # 模型
    config = minimind_mythos_base()
    model = MiniMindMythos(config).to(device)
    
    # 加载预训练权重
    if os.path.exists(pretrain_path):
        checkpoint = torch.load(pretrain_path, map_location=device)
        model.load_state_dict(checkpoint['model'])
        print(f"加载预训练权重: {pretrain_path}")
    
    print(f"模型参数: {model.get_num_params():,}")
    
    # Tokenizer
    tokenizer = SimpleTokenizer(config.vocab_size)
    
    # 数据集
    dataset = SFTDataset(data_path, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=len(loader) * epochs)
    
    # 损失函数（带 mask）
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 训练
    global_step = 0
    total_loss = 0
    
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        
        for batch_idx, (input_ids, target_ids, mask) in enumerate(loader):
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            mask = mask.to(device)
            
            # Forward
            logits, info, _ = model(input_ids, n_loops=n_loops, enable_act=enable_act)
            
            # Loss (只计算 assistant 部分)
            loss_per_token = criterion(logits.view(-1, config.vocab_size), target_ids.view(-1))
            loss = (loss_per_token * mask.view(-1)).sum() / mask.sum()
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            # 统计
            total_loss += loss.item()
            global_step += 1
            
            if batch_idx % 50 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"  Step {global_step}: loss={avg_loss:.4f}, loops={info['loops']}, stable={info['is_stable']}")
        
        # 保存
        checkpoint_path = os.path.join(output_dir, f"sft_epoch{epoch + 1}.pth")
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'config': config,
        }, checkpoint_path)
        print(f"  保存: {checkpoint_path}")
    
    # 最终
    final_path = os.path.join(output_dir, "sft_final.pth")
    torch.save({'model': model.state_dict(), 'config': config}, final_path)
    print(f"\n✅ SFT 完成: {final_path}")
    
    return model


if __name__ == "__main__":
    # 创建测试 SFT 数据
    os.makedirs("dataset", exist_ok=True)
    with open("dataset/sft_t2t_mini.jsonl", 'w') as f:
        for i in range(50):
            conv = {
                "conversations": [
                    {"role": "user", "content": f"问题{i}"},
                    {"role": "assistant", "content": f"答案{i}"},
                ]
            }
            f.write(json.dumps(conv) + "\n")
    
    train_sft(
        data_path="dataset/sft_t2t_mini.jsonl",
        epochs=1,
        batch_size=2,
        n_loops=4,
    )

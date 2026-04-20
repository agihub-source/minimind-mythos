"""
MiniMindMythos 推理脚本
"""
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import MiniMindMythos, minimind_mythos_base
from trainer.dataset import SimpleTokenizer


def chat(model, tokenizer, prompt: str, n_loops: int = 8, enable_act: bool = True):
    """
    与模型对话
    
    Args:
        model: MiniMindMythos 模型
        tokenizer: tokenizer
        prompt: 输入文本
        n_loops: 循环次数
        enable_act: 是否启用 ACT
    
    Returns:
        response: 模型回复
        info: 推理信息
    """
    # 编码
    input_text = f"<|user|>{prompt}<|end|><|assistant|>"
    input_ids = torch.tensor([tokenizer.encode(input_text)], dtype=torch.long)
    
    # 生成
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    
    generated, info = model.generate(
        input_ids,
        max_new_tokens=50,
        n_loops=n_loops,
        temperature=0.7,
        top_k=40,
        enable_act=enable_act,
    )
    
    # 解码
    response = tokenizer.decode(generated[0].tolist())
    
    # 提取 assistant 部分
    if "<|assistant|>" in response:
        response = response.split("<|assistant|>")[1]
        if "<|end|>" in response:
            response = response.split("<|end|>")[0]
    
    return response, info


def interactive_chat(model_path: str = "out/sft_final.pth"):
    """交互式对话"""
    print("=== MiniMindMythos 交互式对话 ===")
    
    # 加载模型
    config = minimind_mythos_base()
    model = MiniMindMythos(config)
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        print(f"加载权重: {model_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    tokenizer = SimpleTokenizer(config.vocab_size)
    
    print("\n开始对话（输入 'quit' 退出）:")
    print("-" * 40)
    
    while True:
        try:
            prompt = input("\n你: ").strip()
            if prompt.lower() == 'quit':
                break
            
            if not prompt:
                continue
            
            response, info = chat(model, tokenizer, prompt, n_loops=8, enable_act=True)
            
            print(f"\n助手: {response}")
            print(f"[推理: {info['avg_loops']:.1f} loops, ρ(A)={info['spectral_radius']:.4f}]")
        
        except KeyboardInterrupt:
            break
    
    print("\n再见！")


if __name__ == "__main__":
    interactive_chat()

"""
MiniMindMythos 数据集
兼容 MiniMind-3 的数据格式
"""
import json
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional


class TextDataset(Dataset):
    """
    文本数据集（用于预训练）
    
    数据格式: {"text": "..."}
    """
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        self.data = []
        with open(data_path, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                self.data.append(item['text'])
        
        print(f"加载 {len(self.data)} 条数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        text = self.data[idx]
        
        # Tokenize
        tokens = self.tokenizer.encode(text)
        
        # Truncate
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        
        # Create input/target
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)
        
        return input_ids, target_ids


class SFTDataset(Dataset):
    """
    SFT 数据集（对话格式）
    
    数据格式: {"conversations": [{"role": "user", "content": "..."}, ...]}
    """
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        self.data = []
        with open(data_path, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                self.data.append(item['conversations'])
        
        print(f"加载 {len(self.data)} 条对话")
    
    def __len__(self):
        return len(self.data)
    
    def format_conversation(self, conversations: List[Dict]) -> str:
        """格式化对话"""
        text = ""
        for msg in conversations:
            role = msg['role']
            content = msg['content']
            
            if role == 'system':
                text += f"<|system|>{content}<|end|>"
            elif role == 'user':
                text += f"<|user|>{content}<|end|>"
            elif role == 'assistant':
                text += f"<|assistant|>{content}<|end|>"
            elif role == 'tool':
                text += f"<|tool|>{content}<|end|>"
        
        return text
    
    def __getitem__(self, idx):
        conversations = self.data[idx]
        text = self.format_conversation(conversations)
        
        # Tokenize
        tokens = self.tokenizer.encode(text)
        
        # Truncate
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        
        # Create input/target
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)
        
        # Mask for assistant responses (only compute loss on assistant)
        mask = torch.zeros_like(target_ids, dtype=torch.bool)
        
        # Find assistant positions
        assistant_start = text.find("<|assistant|>")
        if assistant_start != -1:
            assistant_tokens_start = len(self.tokenizer.encode(text[:assistant_start]))
            mask[assistant_tokens_start:] = True
        
        return input_ids, target_ids, mask


class SimpleTokenizer:
    """简单 Tokenizer（用于测试）"""
    def __init__(self, vocab_size: int = 6400):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
    
    def encode(self, text: str) -> List[int]:
        """简单编码（字符级）"""
        # 实际应使用 BPE tokenizer
        # 这里用简单的字符映射作为示例
        tokens = []
        for char in text:
            tokens.append(ord(char) % self.vocab_size)
        return [self.bos_token_id] + tokens + [self.eos_token_id]
    
    def decode(self, tokens: List[int]) -> str:
        """解码"""
        chars = []
        for token in tokens:
            if token in [self.pad_token_id, self.bos_token_id, self.eos_token_id]:
                continue
            chars.append(chr(token))
        return ''.join(chars)
    
    def __len__(self):
        return self.vocab_size

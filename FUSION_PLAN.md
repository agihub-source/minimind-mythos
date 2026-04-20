# MiniMindMythos 融合方案

## 目标
将 OpenMythos 的 Recurrent-Depth Transformer (RDT) 架构融合到 MiniMind-3，创建 MiniMindMythos。

## 融合策略

### 1. 架构重组
```
MiniMind-3 (原有): N 层堆叠的 TransformerBlock
MiniMindMythos: Prelude + Recurrent Block (循环) + Coda
```

### 2. 层分配
- **Prelude**: 2 层标准 transformer（预处理输入）
- **Recurrent Block**: 4 层循环运行 T 次（核心推理）
- **Coda**: 2 层标准 transformer（输出处理）

### 3. 参数估算
| 组件 | 层数 | 参数（约）|
|------|------|----------|
| Prelude | 2 | 8M |
| Recurrent | 4 × T loops | 16M × T |
| Coda | 2 | 8M |
| Embedding | - | 4M |
| **总计** | - | ~36M (基础) |

### 4. 关键特性移植

#### 从 OpenMythos 移入：
- ✅ LTI Injection (稳定性约束)
- ✅ Loop-index Embedding (循环位置编码)
- ✅ ACT Halting (自适应停止)
- ✅ LoRA Adapter (深度-wise 适配)

#### 保留 MiniMind-3：
- ✅ Tokenizer (6400 词表)
- ✅ 训练数据格式
- ✅ MoE 支持
- ✅ 生态兼容性 (llama.cpp, vllm)

### 5. 新增模块
- Input Injection Module: 每次循环注入原始输入
- Spectral Radius Monitor: 训练时监控 ρ(A) < 1
- Loop Scheduler: 动态调整循环次数

## 技术细节

### LTI Injection 实现
```python
# h_{t+1} = A·h_t + B·e + Transformer(h_t, e)
# 确保 spectral radius ρ(A) < 1
A = Diag(-exp(log_A))  # 负对角矩阵
```

### Loop-index Embedding
```python
# 类似 RoPE，对每个循环步骤添加位置信息
loop_pos = torch.arange(T)
loop_emb = get_rope_embedding(loop_pos)
```

### ACT Halting
```python
# 自适应计算时间
halt_prob = sigmoid(halt_scalar(h_t))
if halt_prob > threshold:
    break  # 提前退出循环
```

## 训练流程
1. Pretrain: 标准预训练，固定 T=4 循环
2. SFT: 监督微调，启用 ACT Halting
3. RLAIF: 强化学习，动态调整循环次数

## 推理优化
- 简单问题: 2-4 loops
- 复杂问题: 8-16 loops
- 最大: 32 loops

## 文件结构
```
minimind-mythos/
├── model/
│   ├── __init__.py
│   ├── config.py          # MythosConfig
│   ├── transformer.py      # TransformerBlock
│   ├── recurrent.py        # RecurrentBlock + LTI
│   ├── injection.py        # Input Injection
│   ├── act_halt.py         # ACT Halting
│   ├── lora_adapter.py     # Depth-wise LoRA
│   └── minimind_mythos.py  # 主模型
├── trainer/
│   ├── train_pretrain.py
│   ├── train_sft.py
│   └── train_rlaif.py
├── tokenizer/
│   └── minimind_tokenizer.py
└── README.md
```

## 预期效果
- 参数量: ~36M (基础) + 动态扩展
- 推理深度: 可调 (2-32 loops)
- 训练稳定性: LTI 保证
- 推理效率: ACT 动态停止

## 时间线
- Week 1: 架构设计与代码移植
- Week 2: Pretrain 测试
- Week 3: SFT + RLAIF
- Week 4: 推理优化与评测


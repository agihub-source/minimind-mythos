# MiniMindMythos

🚀 **融合 MiniMind-3 + OpenMythos 架构的小型语言模型**

## 架构

```
[Prelude] → [Recurrent Block] (循环 T 次) → [Coda]

Prelude:  2 层标准 transformer (预处理)
Recurrent: 4 层循环 × T 次 (核心推理)
Coda:     2 层标准 transformer (输出)
```

## 特性

### 来自 OpenMythos:
- ✅ **LTI Injection**: 线性时不变注入，spectral radius ρ(A) < 1
- ✅ **Loop-index Embedding**: 循环位置编码
- ✅ **ACT Halting**: 自适应计算时间停止
- ✅ **LoRA Adapter**: 深度-wise 适配

### 来自 MiniMind-3:
- ✅ **Tokenizer**: 6400 词表
- ✅ **MoE**: 稀疏专家网络
- ✅ **GQA**: Grouped Query Attention

## 参数配置

| 版本 | 参数量 | max_loops | dim |
|------|--------|-----------|-----|
| small | ~20M | 4 | 256 |
| base | ~36M | 8 | 512 |
| large | ~64M | 16 | 768 |

## 使用方法

```python
from model import MiniMindMythos, minimind_mythos_base

# 加载模型
config = minimind_mythos_base()
model = MiniMindMythos(config)

# 前向传播
input_ids = torch.randint(0, 6400, (1, 16))
logits, info, _ = model(input_ids, n_loops=4)

print(f"循环次数: {info['loops']}")
print(f"Spectral radius: {info['spectral_radius']}")
print(f"稳定性: {info['is_stable']}")

# 生成
generated, info = model.generate(
    input_ids,
    max_new_tokens=50,
    n_loops=8,
    enable_act=True  # ACT自适应停止
)
```

## 核心组件

### LTI Injection
```python
# h_{t+1} = A·h_t + B·e + transformer_out
# 稳定性约束: ρ(A) < 1
A_discrete = exp(Δt · A_continuous)  # ZOH离散化
```

### ACT Halting
```python
# 自适应停止
halt_prob = sigmoid(halt_net(h))
if halt_prob > threshold:
    break  # 提前退出循环
```

## 项目结构

```
minimind-mythos/
├── model/
│   ├── config.py          # 配置类
│   ├── transformer.py      # TransformerBlock
│   ├── injection.py        # LTI Injection
│   ├── recurrent.py        # Recurrent Block
│   └── minimind_mythos.py  # 主模型
├── trainer/                # 训练脚本 (待实现)
├── example.py              # 使用示例
├── FUSION_PLAN.md          # 融合方案
└── README.md
```

## 代码量

- 核心代码: **849 行**
- 参数量: **36M** (base 版本)

## 参考文献

- OpenMythos: https://github.com/kyegomez/OpenMythos
- MiniMind: https://github.com/jingyaogong/minimind
- Parcae: https://arxiv.org/abs/2604.12946
- Universal Transformers: https://arxiv.org/pdf/1807.03819

## License

MIT

## Author

Created by Clawdbot 🦞

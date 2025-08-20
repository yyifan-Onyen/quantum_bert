# Quixer 文本分类实现

本文档说明如何使用修改后的Quixer量子模型进行文本分类任务。

## 实现概览

我们在原有的Quixer语言模型基础上添加了文本分类功能，主要包括：

1. **QuixerClassifier**: 专门用于分类的Quixer模型变体
2. **简化的数据加载器**: 直接处理您现有的IMDB数据
3. **分类训练循环**: 包含softmax概率输出的完整训练流程

## 主要特性

### 1. Softmax输出
- `predict_proba(x)`: 返回softmax概率分布
- `predict(x)`: 返回预测类别
- 训练过程中自动使用CrossEntropyLoss（包含softmax）

### 2. 模型架构
```
量子电路 → 测量期望值 → 分类头（含dropout） → logits → softmax
```

分类头结构：
```
nr_of_measurements → embedding_dim → embedding_dim//2 → num_classes
```

## 文件结构

```
├── quixer/
│   ├── quixer_model.py          # 原模型 + QuixerClassifier
│   └── setup_training.py        # 训练函数（已扩展）
├── dev/
│   ├── simple_data_loader.py    # IMDB数据加载器
│   └── check_data.py            # 数据检查脚本
└── run_classification.py        # 主运行脚本
```

## 使用方法

### 1. 快速开始

```bash
cd /home/myid/yz44466/Quixer
python run_classification.py
```

### 2. 自定义配置

修改 `run_classification.py` 中的超参数：

```python
hyperparams = {
    "qubits": 4,          # 量子比特数
    "layers": 2,          # QSVT多项式度数
    "ansatz_layers": 2,   # 参数化电路层数
    "window": 128,        # 序列长度
    "epochs": 3,          # 训练轮数
    "batch_size": 8,      # 批次大小
    "lr": 0.001,          # 学习率
    "dimension": 64,      # 嵌入维度
}
```

### 3. 数据配置

默认使用您现有的IMDB数据：
- 训练集: `/home/myid/yz44466/Quixer/imdb/plain_text/train-00000-of-00001.parquet`
- 测试集: `/home/myid/yz44466/Quixer/imdb/plain_text/test-00000-of-00001.parquet`

可以在 `load_imdb_data()` 中调整：
- `train_size`: 限制训练样本数量（用于快速测试）
- `max_length`: 序列最大长度
- `batch_size`: 批次大小

## 模型使用示例

### 训练后的推理

```python
import torch
from quixer.setup_training import create_model

# 加载训练好的模型
model = create_model(hyperparams, device, vocab_size, num_classes=2)
model.load_state_dict(torch.load('model.pth'))
model.eval()

# 预测概率（包含softmax）
with torch.no_grad():
    probabilities = model.predict_proba(text_tokens)
    predictions = model.predict(text_tokens)
    
print(f"Negative probability: {probabilities[0][0]:.3f}")
print(f"Positive probability: {probabilities[0][1]:.3f}")
print(f"Predicted class: {predictions[0].item()}")
```

## 性能说明

### 计算资源
- **推荐**: GPU（CUDA）
- **CPU**: 可用，但会较慢
- **内存**: 量子态模拟需要指数空间 O(2^n_qubits)

### 超参数建议
- **快速测试**: qubits=4, window=128, batch_size=8
- **更好性能**: qubits=6, window=256, batch_size=16
- **完整训练**: qubits=8, window=512, batch_size=32

## 输出解释

训练过程中您会看到：

```
Epoch 1/3
Training: 100%|██████████| 125/125 [02:30<00:00]
Batch 0, Loss: 0.7234
Batch 100, Loss: 0.6123
Train Loss: 0.6456
Evaluating: 100%|██████████| 3125/3125 [01:15<00:00]
Test Loss: 0.6234, Test Acc: 0.6780
New best accuracy: 0.6780

Final Results:
Test Loss: 0.6234, Test Acc: 0.6780
Classification Report:
              precision    recall  f1-score   support
           0       0.67      0.69      0.68     12500
           1       0.68      0.66      0.67     12500
    accuracy                           0.68     25000

Sample predictions with probabilities:
Sample 1:
  True label: Positive
  Predicted: Positive
  Softmax probabilities:
    Negative: 0.234
    Positive: 0.766
    Sum: 1.000 (should be ~1.0)
```

## 故障排除

### 常见问题

1. **内存不足**: 减少 `qubits`, `batch_size` 或 `window`
2. **训练太慢**: 减少 `train_size` 进行快速测试
3. **精度不佳**: 增加 `epochs`, `dimension` 或调整学习率

### 调试模式

在 `run_classification.py` 中设置更小的参数进行测试：

```python
# 最小测试配置
hyperparams = {
    "qubits": 3,
    "window": 64,
    "batch_size": 4,
    "epochs": 1,
}

# 使用很少的数据
train_size = 100
```

## 扩展

### 其他数据集
修改 `simple_data_loader.py` 中的数据路径和处理逻辑。

### 多分类
将 `num_classes` 参数改为实际类别数：

```python
model = create_model(hyperparams, device, len(vocab), num_classes=5)  # 5分类
```

### 保存模型
在训练循环中添加：

```python
torch.save(model.state_dict(), 'quixer_classifier.pth')
```

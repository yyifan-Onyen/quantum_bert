import torch
import sys
import os
sys.path.append('/home/myid/yz44466/Quixer')

from dev.simple_data_loader import load_imdb_data
from quixer.setup_training import create_model, initialise_weights, train_classification_cycle

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 超参数 - 先用较小的配置进行测试
    hyperparams = {
        "qubits": 4,  # 减少量子比特数
        "layers": 2,  # 减少层数
        "ansatz_layers": 2,
        "window": 128,  # 较短的序列长度
        "epochs": 3,   # 先用少的epochs测试
        "dropout": 0.1,
        "lr": 0.001,
        "wd": 0.0001,
        "eps": 1e-10,
        "batch_size": 8,  # 小批次
        "max_grad_norm": 5.0,
        "model": "QuixerClassifier",
        "dimension": 64,
    }
    
    print("Configuration:")
    for key, value in hyperparams.items():
        print(f"  {key}: {value}")
    print()
    
    # 加载数据（使用较小的训练集进行快速测试）
    print("Loading IMDB data...")
    vocab, (train_loader, test_loader) = load_imdb_data(
        max_length=hyperparams["window"],
        batch_size=hyperparams["batch_size"],
        train_size=1000  # 只使用1000个样本进行快速测试
    )
    
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    print()
    
    # 创建模型
    print("Creating QuixerClassifier model...")
    model = create_model(hyperparams, device, len(vocab), num_classes=2)
    
    # 初始化权重
    initialise_weights(model)
    model = model.to(device)
    
    # 计算模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print()
    
    # 训练
    print("Starting training...")
    final_accuracy = train_classification_cycle(
        model, hyperparams, train_loader, test_loader, device
    )
    
    print(f"\n{'='*50}")
    print(f"Training completed!")
    print(f"Final test accuracy: {final_accuracy:.4f}")
    
    # 展示softmax概率示例
    print(f"\n{'='*50}")
    print("Demonstrating softmax probabilities:")
    
    model.eval()
    with torch.no_grad():
        # 获取一些测试样本
        sample_data, sample_labels = next(iter(test_loader))
        sample_data = sample_data[:3].to(device)  # 取前3个样本
        sample_labels = sample_labels[:3]
        
        # 获取softmax概率
        probabilities = model.predict_proba(sample_data)
        predictions = model.predict(sample_data)
        
        for i in range(3):
            prob_neg, prob_pos = probabilities[i].cpu().numpy()
            pred = predictions[i].cpu().item()
            true_label = sample_labels[i].item()
            
            print(f"\nSample {i+1}:")
            print(f"  True label: {'Positive' if true_label == 1 else 'Negative'}")
            print(f"  Predicted: {'Positive' if pred == 1 else 'Negative'}")
            print(f"  Softmax probabilities:")
            print(f"    Negative: {prob_neg:.3f}")
            print(f"    Positive: {prob_pos:.3f}")
            
            # 验证softmax性质：概率和为1
            prob_sum = prob_neg + prob_pos
            print(f"    Sum: {prob_sum:.3f} (should be ~1.0)")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    except Exception as e:
        print(f"\nError occurred: {e}")
        import traceback
        traceback.print_exc()

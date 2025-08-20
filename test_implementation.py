#!/usr/bin/env python3
"""
测试Quixer分类实现的基本功能
"""

import sys
import os
sys.path.append('/home/myid/yz44466/Quixer')

def test_imports():
    """测试所有模块是否能正确导入"""
    print("Testing imports...")
    
    try:
        import torch
        print("✓ PyTorch imported successfully")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        from dev.simple_data_loader import load_imdb_data, SimpleIMDBDataset
        print("✓ Data loader imported successfully")
    except ImportError as e:
        print(f"✗ Data loader import failed: {e}")
        return False
    
    try:
        from quixer.quixer_model import QuixerClassifier
        print("✓ QuixerClassifier imported successfully")
    except ImportError as e:
        print(f"✗ QuixerClassifier import failed: {e}")
        return False
    
    try:
        from quixer.setup_training import create_model, train_classification_cycle
        print("✓ Training functions imported successfully")
    except ImportError as e:
        print(f"✗ Training functions import failed: {e}")
        return False
    
    return True

def test_data_loading():
    """测试数据加载是否正常"""
    print("\nTesting data loading...")
    
    try:
        from dev.simple_data_loader import load_imdb_data
        
        # 加载小样本数据
        vocab, (train_loader, test_loader) = load_imdb_data(
            max_length=64,
            batch_size=4,
            train_size=10  # 只加载10个样本
        )
        
        print(f"✓ Data loaded successfully")
        print(f"  Vocabulary size: {len(vocab)}")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Test batches: {len(test_loader)}")
        
        # 测试数据批次
        sample_batch = next(iter(train_loader))
        data, labels = sample_batch
        print(f"  Batch shape: {data.shape}, Labels shape: {labels.shape}")
        
        return True, vocab
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        return False, None

def test_model_creation():
    """测试模型创建"""
    print("\nTesting model creation...")
    
    try:
        from quixer.setup_training import create_model, initialise_weights
        import torch
        
        device = torch.device("cpu")  # 使用CPU进行测试
        
        # 最小配置
        hyperparams = {
            "qubits": 3,
            "layers": 1,
            "ansatz_layers": 1,
            "window": 64,
            "dropout": 0.1,
            "batch_size": 4,
            "model": "QuixerClassifier",
            "dimension": 32,
        }
        
        vocab_size = 1000  # 假设的词汇表大小
        
        model = create_model(hyperparams, device, vocab_size, num_classes=2)
        initialise_weights(model)
        
        print("✓ Model created successfully")
        
        # 统计参数
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Total parameters: {total_params:,}")
        
        return True, model
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False, None

def test_model_forward():
    """测试模型前向传播"""
    print("\nTesting model forward pass...")
    
    try:
        from quixer.setup_training import create_model, initialise_weights
        import torch
        
        device = torch.device("cpu")
        
        hyperparams = {
            "qubits": 3,
            "layers": 1,
            "ansatz_layers": 1,
            "window": 16,  # 很短的序列
            "dropout": 0.1,
            "batch_size": 2,
            "model": "QuixerClassifier",
            "dimension": 32,
        }
        
        vocab_size = 100
        model = create_model(hyperparams, device, vocab_size, num_classes=2)
        initialise_weights(model)
        model.eval()
        
        # 创建假数据
        batch_size = 2
        seq_length = hyperparams["window"]
        fake_input = torch.randint(0, vocab_size, (batch_size, seq_length))
        
        print(f"  Input shape: {fake_input.shape}")
        
        # 前向传播
        with torch.no_grad():
            logits, prob = model(fake_input)
            print(f"  Output logits shape: {logits.shape}")
            print(f"  Output logits: {logits}")
            
            # 测试softmax
            probabilities = model.predict_proba(fake_input)
            predictions = model.predict(fake_input)
            
            print(f"  Softmax probabilities shape: {probabilities.shape}")
            print(f"  Softmax probabilities: {probabilities}")
            print(f"  Predictions: {predictions}")
            
            # 验证softmax性质：概率和为1
            prob_sums = probabilities.sum(dim=-1)
            print(f"  Probability sums: {prob_sums} (should be ~1.0)")
        
        print("✓ Model forward pass successful")
        return True
    except Exception as e:
        print(f"✗ Model forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("=" * 50)
    print("Quixer Classification Implementation Test")
    print("=" * 50)
    
    # 测试导入
    if not test_imports():
        print("\n❌ Import test failed. Please check dependencies.")
        return
    
    # 测试数据加载
    data_success, vocab = test_data_loading()
    if not data_success:
        print("\n❌ Data loading test failed.")
        return
    
    # 测试模型创建
    model_success, model = test_model_creation()
    if not model_success:
        print("\n❌ Model creation test failed.")
        return
    
    # 测试前向传播
    if not test_model_forward():
        print("\n❌ Forward pass test failed.")
        return
    
    print("\n" + "=" * 50)
    print("🎉 All tests passed! Implementation is ready.")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Run the full training: python run_classification.py")
    print("2. Check the classification README for more details")
    print("3. Adjust hyperparameters based on your needs")

if __name__ == "__main__":
    main()

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
from typing import Tuple

class SimpleIMDBDataset(Dataset):
    def __init__(self, texts, labels, vocab, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        # 分词并转换为索引
        tokens = self.tokenizer(text)[:self.max_length]  # 截断
        token_ids = [self.vocab[token] for token in tokens]  # vocab已设置默认为<unk>
        
        # 填充到固定长度
        if len(token_ids) < self.max_length:
            token_ids.extend([self.vocab["<pad>"]] * (self.max_length - len(token_ids)))
        
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)

def load_imdb_data(max_length=256, batch_size=16, train_size=None) -> Tuple[any, Tuple[DataLoader, DataLoader]]:
    """加载IMDB数据"""
    
    # 加载数据
    train_df = pd.read_parquet('/home/myid/yz44466/Quixer/imdb/plain_text/train-00000-of-00001.parquet')
    test_df = pd.read_parquet('/home/myid/yz44466/Quixer/imdb/plain_text/test-00000-of-00001.parquet')
    
    # 如果指定了训练集大小，则进行采样（用于快速测试）
    if train_size and train_size < len(train_df):
        train_df = train_df.sample(n=train_size, random_state=42).reset_index(drop=True)
    
    print(f"Train set size: {len(train_df)}")
    print(f"Test set size: {len(test_df)}")
    
    # 分词器
    tokenizer = get_tokenizer("basic_english")
    
    # 构建词汇表
    def yield_tokens(texts):
        for text in texts:
            yield tokenizer(str(text))
    
    print("Building vocabulary...")
    vocab = build_vocab_from_iterator(
        yield_tokens(train_df['text'].tolist()),
        specials=["<pad>", "<unk>", "<eos>"],
        max_tokens=10000  # 限制词汇表大小
    )
    vocab.set_default_index(vocab["<unk>"])
    
    print(f"Vocabulary size: {len(vocab)}")
    
    # 创建数据集
    train_dataset = SimpleIMDBDataset(
        train_df['text'].tolist(), 
        train_df['label'].tolist(),
        vocab, tokenizer, max_length
    )
    
    test_dataset = SimpleIMDBDataset(
        test_df['text'].tolist(),
        test_df['label'].tolist(), 
        vocab, tokenizer, max_length
    )
    
    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return vocab, (train_loader, test_loader)

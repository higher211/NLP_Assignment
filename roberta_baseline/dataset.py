"""
RoBERTa NER 数据集
=============================================
从本地 JSONL 加载 CLUENER2020，
用 BertTokenizerFast 做 tokenization + BIO 标签对齐。
=============================================
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast

from utils.metrics import LABEL_LIST, LABEL2ID


# ==============================
# 1. 标签初始化
# ==============================

label_list = LABEL_LIST
label2id = LABEL2ID
id2label = {i: l for l, i in label2id.items()}
num_labels = len(label_list)

# ==============================
# 2. Tokenizer
# ==============================

tokenizer = BertTokenizerFast.from_pretrained("hfl/chinese-roberta-wwm-ext")


# ==============================
# 3. 标签对齐函数
# ==============================

def align_labels_with_tokens(labels, word_ids):
    """将字符级 BIO 标签对齐到 token 级别。"""
    aligned = []
    for word_id in word_ids:
        if word_id is None:
            aligned.append(-100)
        else:
            aligned.append(labels[word_id])
    return aligned


# ==============================
# 4. 自定义 Dataset 类
# ==============================

class CLUENERDataset(Dataset):
    """从本地 JSONL 加载 CLUENER2020 并实时编码。"""

    def __init__(self, data_path: str, max_length: int = 128):
        self.max_length = max_length
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]
        entities = item.get("entities", [])

        # 构建字符级 BIO 标签
        char_labels = [0] * len(text)  # 0 = O

        for ent in entities:
            entity_text = ent["entity"]
            entity_type = ent["type"]
            start = 0
            while True:
                pos = text.find(entity_text, start)
                if pos == -1:
                    break
                if char_labels[pos] == 0:
                    char_labels[pos] = label2id.get(f"B-{entity_type}", 0)
                    for i in range(1, len(entity_text)):
                        if pos + i < len(text):
                            char_labels[pos + i] = label2id.get(f"I-{entity_type}", 0)
                start = pos + 1

        # Tokenization
        encoding = tokenizer(
            list(text),
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        # 对齐标签到 token 级别
        word_ids = encoding.word_ids()
        labels = []
        for word_id in word_ids:
            if word_id is None:
                labels.append(-100)
            else:
                labels.append(char_labels[word_id])

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# ==============================
# 5. 加载数据集
# ==============================

def load_cluener_dataset(data_dir: str = "data/raw"):
    """加载 train/validation/test 三个 Dataset。"""
    train_ds = CLUENERDataset(os.path.join(data_dir, "train.jsonl"))
    valid_ds = CLUENERDataset(os.path.join(data_dir, "validation.jsonl"))
    test_ds = CLUENERDataset(os.path.join(data_dir, "test.jsonl"))
    return train_ds, valid_ds, test_ds


if __name__ == "__main__":
    train_ds, valid_ds, test_ds = load_cluener_dataset()
    print(f"train: {len(train_ds)}, valid: {len(valid_ds)}, test: {len(test_ds)}")
    print(f"标签数: {num_labels}")
    sample = train_ds[0]
    print(f"第一条 input_ids shape: {sample['input_ids'].shape}")
    print(f"第一条 labels shape: {sample['labels'].shape}")
    print(f"非 -100 标签数: {(sample['labels'] != -100).sum().item()}")

"""
数据格式转换工具
=============================================
CLUENER2020 原始格式 ↔ BIO 标注 ↔ 指令微调格式
=============================================
"""

import json
import os
import random
from typing import List, Dict, Optional

from datasets import load_dataset, Dataset, DatasetDict
from utils.metrics import LABEL_LIST, LABEL2ID, TYPE_ZH


# ==============================
# CLUENER2020 标签映射（RICAR03/cluener2020 版）
# ==============================

# 该数据集的 ner_tags 是整数，对应以下 ClassLabel
DATASET_LABELS = [
    'O', 'B-address', 'B-book', 'B-company', 'B-game', 'B-government',
    'B-movie', 'B-name', 'B-organization', 'B-position', 'B-scene',
    'I-address', 'I-book', 'I-company', 'I-game', 'I-government',
    'I-movie', 'I-name', 'I-organization', 'I-position', 'I-scene',
]
ID2TAG = {i: tag for i, tag in enumerate(DATASET_LABELS)}


def download_cluener(
    save_dir: str = "data/raw",
    seed: int = 42,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
):
    """
    从 HuggingFace 镜像下载 CLUENER2020 并保存为 JSONL。
    原数据集只有 train 集，自动按比例切分为 train/validation/test。

    每条记录格式:
      {"text": "原文本", "entities": [{"entity": "...", "type": "..."}, ...]}
    """
    os.makedirs(save_dir, exist_ok=True)

    # 加载数据集（只有 train split）
    ds = load_dataset("RICAR03/cluener2020", split="train")
    data = list(ds)
    random.seed(seed)
    random.shuffle(data)

    total = len(data)
    val_end = int(total * val_ratio)
    test_end = val_end + int(total * test_ratio)

    splits = {
        "train": data[test_end:],
        "validation": data[:val_end],
        "test": data[val_end:test_end],
    }

    for split_name, split_data in splits.items():
        save_path = os.path.join(save_dir, f"{split_name}.jsonl")
        with open(save_path, "w", encoding="utf-8") as f:
            for item in split_data:
                tokens = item["tokens"]
                ner_tags = item["ner_tags"]
                text = "".join(tokens)

                # 从 ner_tags 重建 entities
                entities = []
                i = 0
                while i < len(ner_tags):
                    tag_id = ner_tags[i]
                    tag_str = ID2TAG.get(tag_id, "O")
                    if tag_str.startswith("B-"):
                        ent_type = tag_str[2:]
                        ent_text = tokens[i]
                        j = i + 1
                        while j < len(ner_tags):
                            next_tag = ID2TAG.get(ner_tags[j], "O")
                            if next_tag == f"I-{ent_type}":
                                ent_text += tokens[j]
                                j += 1
                            else:
                                break
                        entities.append({"entity": ent_text, "type": ent_type})
                        i = j
                    else:
                        i += 1

                record = {"text": text, "entities": entities}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[✓] {split_name}: {len(split_data)} 条 → {save_path} (entities示例: {entities[:2]})")

    print(f"\n总计: {total} 条 | train: {len(splits['train'])} / val: {len(splits['validation'])} / test: {len(splits['test'])}")


def convert_to_bio(text: str, entities: List[Dict]) -> List[str]:
    """
    将实体列表转换为字符级 BIO 标签。

    Args:
        text: 原始文本
        entities: [{"entity": "...", "type": "..."}, ...]

    Returns:
        与 len(text) 等长的 BIO 标签列表
    """
    labels = ["O"] * len(text)

    for ent in entities:
        entity_text = ent["entity"]
        entity_type = ent["type"]

        # 中文类型 → 英文类型
        rev_map = {v: k for k, v in TYPE_ZH.items()}
        eng_type = rev_map.get(entity_type, entity_type)

        # 查找所有出现位置
        start = 0
        while start < len(text):
            pos = text.find(entity_text, start)
            if pos == -1:
                break
            if labels[pos] == "O":
                labels[pos] = f"B-{eng_type}"
                for i in range(1, len(entity_text)):
                    if pos + i < len(text):
                        labels[pos + i] = f"I-{eng_type}"
            start = pos + 1

    return labels


def convert_to_instruction(text: str, entities: List[Dict]) -> Dict:
    """
    将 NER 数据转换为指令微调格式。
    
    Returns:
        {"instruction": str, "input": str, "output": str}
    """
    # 实体类型转中文
    zh_entities = []
    for e in entities:
        zh_type = TYPE_ZH.get(e["type"], e["type"])
        zh_entities.append({"entity": e["entity"], "type": zh_type})

    output_str = json.dumps(zh_entities, ensure_ascii=False)

    return {
        "instruction": "请抽取文本中所有命名实体，以JSON数组格式返回，每个实体包含entity（实体文本）和type（实体类别）。",
        "input": text,
        "output": output_str,
    }


def convert_dataset_to_bio(
    input_dir: str = "data/raw",
    output_dir: str = "data/processed",
    split: str = "train",
):
    """将原始数据转换为 BIO 格式并保存。"""
    os.makedirs(output_dir, exist_ok=True)

    input_path = os.path.join(input_dir, f"{split}.jsonl")
    output_path = os.path.join(output_dir, f"{split}_bio.jsonl")

    if not os.path.exists(input_path):
        print(f"[!] 文件不存在: {input_path}")
        return

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            item = json.loads(line.strip())
            text = item["text"]
            entities = item.get("entities", [])
            bio_labels = convert_to_bio(text, entities)

            record = {
                "text": text,
                "bio_labels": bio_labels,
                "label_ids": [LABEL2ID.get(l, 0) for l in bio_labels],
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[✓] BIO 格式已保存: {output_path}")


def convert_dataset_to_instruction(
    input_dir: str = "data/raw",
    output_dir: str = "data/processed",
):
    """将数据集转换为指令微调格式。"""
    os.makedirs(output_dir, exist_ok=True)

    for split in ["train", "validation", "test"]:
        input_path = os.path.join(input_dir, f"{split}.jsonl")
        if not os.path.exists(input_path):
            print(f"[!] 文件不存在: {input_path}")
            continue

        output_path = os.path.join(output_dir, f"{split}_instruction.jsonl")
        with open(input_path, "r", encoding="utf-8") as fin, \
             open(output_path, "w", encoding="utf-8") as fout:
            for line in fin:
                item = json.loads(line.strip())
                converted = convert_to_instruction(item["text"], item.get("entities", []))
                fout.write(json.dumps(converted, ensure_ascii=False) + "\n")

        print(f"[✓] 指令格式已保存: {output_path}")


def load_jsonl(path: str) -> List[Dict]:
    """加载 JSONL 文件。"""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

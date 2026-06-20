"""
LoRA 微调数据集
=============================================
将 CLUENER2020 的 NER 标注转换为指令微调格式，
用于训练 LoRA 适配器。
=============================================
"""

import json
import os
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Optional

from utils.convert_format import load_jsonl
from utils.metrics import TYPE_ZH


class NERInstructionDataset(Dataset):
    """
    将 NER 数据转为 instruction-tuning 格式的数据集。

    每条数据格式：
        instruction: 任务指令
        input: 输入文本
        output: JSON 格式的实体列表
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 512,
        max_samples: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_and_convert(data_path, max_samples)

    def _load_and_convert(self, data_path: str, max_samples: Optional[int]) -> List[Dict]:
        """加载并转换为指令格式。"""
        raw_data = load_jsonl(data_path)

        if max_samples:
            raw_data = raw_data[:max_samples]

        converted = []
        for item in raw_data:
            text = item["text"]
            entities = item.get("entities", [])

            # 实体类型中文映射
            zh_entities = []
            for e in entities:
                zh_type = TYPE_ZH.get(e["type"], e["type"])
                zh_entities.append({"entity": e["entity"], "type": zh_type})

            output_str = json.dumps(zh_entities, ensure_ascii=False)

            converted.append({
                "instruction": "请抽取文本中所有命名实体，以JSON数组格式返回。",
                "input": text,
                "output": output_str,
            })

        return converted

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Qwen 格式
        prompt = (
            f"<|im_start|>system\n你是一个命名实体识别系统。<|im_end|>\n"
            f"<|im_start|>user\n{item['instruction']}\n{item['input']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        full_text = prompt + item["output"] + "<|im_end|>"

        # Tokenize
        tokenized = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # labels: prompt 部分 mask 掉（设为 -100）
        prompt_len = len(self.tokenizer(prompt)["input_ids"])
        labels = tokenized["input_ids"].clone()
        labels[0, :prompt_len] = -100

        return {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
            "labels": labels.squeeze(0),
        }


def prepare_lora_data(
    raw_dir: str = "data/raw",
    output_dir: str = "data/processed",
):
    """准备 LoRA 训练/验证/测试数据。"""
    os.makedirs(output_dir, exist_ok=True)

    split_map = {
        "train": "train",
        "validation": "validation",
        "test": "test",
    }

    for raw_name, out_name in split_map.items():
        raw_path = os.path.join(raw_dir, f"{raw_name}.jsonl")
        if not os.path.exists(raw_path):
            print(f"[!] 跳过: {raw_path}")
            continue

        data = load_jsonl(raw_path)
        out_path = os.path.join(output_dir, f"{out_name}_instruction.jsonl")

        with open(out_path, "w", encoding="utf-8") as f:
            for item in data:
                text = item["text"]
                entities = item.get("entities", [])
                zh_entities = [
                    {"entity": e["entity"], "type": TYPE_ZH.get(e["type"], e["type"])}
                    for e in entities
                ]
                record = {
                    "instruction": "请抽取文本中所有命名实体，以JSON数组格式返回。",
                    "input": text,
                    "output": json.dumps(zh_entities, ensure_ascii=False),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[✓] {out_name}: {len(data)} 条 → {out_path}")


if __name__ == "__main__":
    prepare_lora_data()

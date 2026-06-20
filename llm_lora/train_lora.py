"""
LLM + LoRA 微调训练脚本（CPU/无GPU优化版）
=============================================
方法来源：Hu et al., 2021 — LoRA
          Dettmers et al., 2023 — QLoRA

你的硬件：Intel UHD Graphics 770（无CUDA）
→ 使用超小模型 Qwen2.5-0.5B + CPU 模式
→ 或用 Google Colab 跑 3B 模型

LoRA 配置：
  r=8, alpha=16, dropout=0.05
  target_modules=["q_proj", "v_proj"]

用法：
  # CPU 模式（本地）
  python llm_lora/train_lora.py

  # Colab 模式（推荐）
  python llm_lora/train_lora.py --mode colab
=============================================
"""

import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType

from llm_lora.dataset import NERInstructionDataset
from utils.logger import setup_logger

logger = setup_logger("LoRA")


# ==============================
# 1. 配置
# ==============================

# CPU 模式：用最小模型
CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Colab 模式：可以用更大模型
COLAB_MODEL = "Qwen/Qwen2.5-3B-Instruct"

LORA_CONFIG = {
    "r": 8,
    "lora_alpha": 16,
    "target_modules": ["q_proj", "v_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

TRAIN_CONFIG = {
    "num_epochs": 3,
    "batch_size": 2,        # CPU 用小 batch
    "grad_accum": 4,        # 梯度累积模拟大 batch
    "learning_rate": 2e-4,
    "max_seq_length": 256,  # CPU 用短序列
    "warmup_ratio": 0.03,
    "logging_steps": 10,
    "save_steps": 200,
    "max_train_samples": 200,   # CPU 少量训练
    "max_eval_samples": 50,
}


def create_lora_model(model_name: str, use_4bit: bool = False):
    """创建 LoRA 模型。"""
    logger.info(f"加载模型: {model_name}")

    # 量化配置（仅在 Colab GPU 下启用）
    bnb_config = None
    if use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float32,  # CPU 用 float32
    )

    # 应用 LoRA
    lora_config = LoraConfig(**LORA_CONFIG)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def train(mode: str = "cpu"):
    """执行 LoRA 微调。"""
    logger.info("=" * 50)
    logger.info(f"LLM + LoRA 训练 (mode={mode})")
    logger.info("=" * 50)

    # 模型选择
    model_name = CPU_MODEL if mode == "cpu" else COLAB_MODEL
    use_4bit = mode == "colab"  # Colab 用 QLoRA

    # 创建模型
    model, tokenizer = create_lora_model(model_name, use_4bit)

    # 加载数据
    data_dir = "data/processed"
    train_dataset = NERInstructionDataset(
        os.path.join(data_dir, "train_instruction.jsonl"),
        tokenizer,
        max_length=TRAIN_CONFIG["max_seq_length"],
        max_samples=TRAIN_CONFIG["max_train_samples"],
    )
    eval_dataset = NERInstructionDataset(
        os.path.join(data_dir, "validation_instruction.jsonl"),
        tokenizer,
        max_length=TRAIN_CONFIG["max_seq_length"],
        max_samples=TRAIN_CONFIG["max_eval_samples"],
    )

    logger.info(f"训练集: {len(train_dataset)} | 验证集: {len(eval_dataset)}")

    # 训练参数
    output_dir = "results/lora"
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=TRAIN_CONFIG["num_epochs"],
        per_device_train_batch_size=TRAIN_CONFIG["batch_size"],
        per_device_eval_batch_size=TRAIN_CONFIG["batch_size"] * 2,
        gradient_accumulation_steps=TRAIN_CONFIG["grad_accum"],
        learning_rate=TRAIN_CONFIG["learning_rate"],
        warmup_ratio=TRAIN_CONFIG["warmup_ratio"],
        logging_steps=TRAIN_CONFIG["logging_steps"],
        save_steps=TRAIN_CONFIG["save_steps"],
        evaluation_strategy="steps",
        eval_steps=TRAIN_CONFIG["save_steps"],
        save_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        no_cuda=not torch.cuda.is_available(),
        fp16=False,
        bf16=False,
        remove_unused_columns=False,
        dataloader_num_workers=1,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # 训练
    logger.info("开始训练...")
    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time
    logger.info(f"训练完成，耗时: {train_time:.1f} 秒")

    # 保存
    final_path = os.path.join(output_dir, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"模型已保存到 {final_path}")

    # 保存结果
    results = {
        "method": "LLM + LoRA",
        "base_model": model_name,
        "mode": mode,
        "lora_config": LORA_CONFIG,
        "training_time_seconds": round(train_time, 2),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

    with open(os.path.join(output_dir, "lora.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"结果已保存到 {output_dir}/lora.json")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cpu", "colab"], default="cpu",
                       help="cpu=本地CPU模式(0.5B), colab=Colab GPU模式(3B)")
    args = parser.parse_args()

    train(mode=args.mode)

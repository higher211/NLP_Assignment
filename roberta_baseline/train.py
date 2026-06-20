"""
RoBERTa NER 训练脚本
=============================================
CPU 优化版（Intel UHD Graphics 770 → 无 CUDA）
batch_size=8, epochs=3, 小规模快速验证

使用方法：
  python roberta_baseline/train.py
=============================================
"""

import os
import json
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import (
    TrainingArguments,
    Trainer,
)
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report

from roberta_baseline.dataset import load_cluener_dataset, id2label
from roberta_baseline.model import create_model
from utils.logger import setup_logger

logger = setup_logger("RoBERTa")


# ==============================
# 1. 训练配置（CPU 优化）
# ==============================

OUTPUT_DIR = "results/roberta"

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    
    # CPU 优化参数
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    dataloader_num_workers=1,
    use_cpu=True,  # 强制 CPU（transformers 5.x）
    
    # 学习率
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=200,  # warmup_ratio 在 transformers 5.x 已弃用
    
    # 训练轮数
    num_train_epochs=3,
    
    # 评估与保存（transformers 5.x: evaluation_strategy→eval_strategy）
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_f1",
    greater_is_better=True,
    
    # 日志
    logging_strategy="steps",
    logging_steps=50,
    report_to="none",
    
    # 梯度
    gradient_accumulation_steps=2,
    max_grad_norm=1.0,
    
    # FP32（CPU 不支持 fp16）
    fp16=False,
    bf16=False,
)


# ==============================
# 2. 评估指标
# ==============================

def compute_metrics(eval_pred):
    """使用 seqeval 计算实体级 F1。"""
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=-1)

    # 将 id 转为标签
    true_labels = []
    true_predictions = []

    for pred_seq, label_seq in zip(predictions, labels):
        pred_labels = []
        gold_labels = []
        for p, l in zip(pred_seq, label_seq):
            if l != -100:  # 忽略 padding
                pred_labels.append(id2label[p])
                gold_labels.append(id2label[l])
        true_predictions.append(pred_labels)
        true_labels.append(gold_labels)

    return {
        "precision": round(precision_score(true_labels, true_predictions), 4),
        "recall": round(recall_score(true_labels, true_predictions), 4),
        "f1": round(f1_score(true_labels, true_predictions), 4),
    }


# ==============================
# 3. 训练
# ==============================

def train():
    logger.info("=" * 50)
    logger.info("RoBERTa NER 训练 (CPU 模式)")
    logger.info("=" * 50)

    # 加载数据
    logger.info("加载数据集...")
    train_ds, eval_ds, test_ds = load_cluener_dataset()
    logger.info(f"训练集: {len(train_ds)} | 验证集: {len(eval_ds)} | 测试集: {len(test_ds)}")

    # 创建模型
    logger.info("创建模型...")
    model = create_model()
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数: {total_params:,}")

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
    )

    # 训练
    logger.info("开始训练...")
    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time
    logger.info(f"训练完成，耗时: {train_time:.1f} 秒")

    # 测试评估
    logger.info("测试集评估...")
    test_results = trainer.predict(test_ds)
    test_metrics = compute_metrics((test_results.predictions, test_results.label_ids))
    logger.info(f"测试集 F1: {test_metrics['f1']:.4f}")

    # 保存模型
    model.save_pretrained(f"{OUTPUT_DIR}/final_model")
    logger.info(f"模型已保存到 {OUTPUT_DIR}/final_model")

    # 保存结果
    results = {
        "method": "RoBERTa Full Fine-tuning",
        "model": "hfl/chinese-roberta-wwm-ext",
        "device": "CPU",
        "training_time_seconds": round(train_time, 2),
        "test_results": test_metrics,
        "total_parameters": total_params,
    }
    with open(f"{OUTPUT_DIR}/roberta.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"结果已保存到 {OUTPUT_DIR}/roberta.json")

    return results


if __name__ == "__main__":
    train()

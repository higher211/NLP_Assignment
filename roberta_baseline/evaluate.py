"""
RoBERTa NER 评估脚本
=============================================
加载已训练模型，在测试集上做详细评估 + 错误分析。
=============================================
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForTokenClassification
from seqeval.metrics import classification_report

from roberta_baseline.dataset import load_cluener_dataset, id2label
from utils.metrics import error_analysis
from utils.logger import setup_logger

logger = setup_logger("RoBERTa-Eval")


def evaluate():
    logger.info("=" * 50)
    logger.info("RoBERTa NER 详细评估")
    logger.info("=" * 50)

    # 加载数据
    _, _, test_ds = load_cluener_dataset()
    logger.info(f"测试集: {len(test_ds)} 条")

    # 加载模型
    model_path = "results/roberta/final_model"
    if not os.path.exists(model_path):
        logger.error(f"模型不存在: {model_path}，请先运行 train.py")
        return

    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.eval()

    # 推理
    all_preds = []
    all_golds = []

    for i in range(len(test_ds)):
        item = test_ds[i]
        input_ids = item["input_ids"].unsqueeze(0)
        attention_mask = item["attention_mask"].unsqueeze(0)
        labels = item["labels"]

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=-1).squeeze(0)

        # 转为标签文本
        pred_labels = []
        gold_labels = []
        for p, l in zip(preds, labels):
            l_item = l.item()
            if l_item != -100:
                pred_labels.append(id2label[p.item()])
                gold_labels.append(id2label[l_item])

        all_preds.append(pred_labels)
        all_golds.append(gold_labels)

    # seqeval 详细报告
    report = classification_report(all_golds, all_preds, output_dict=True)
    logger.info("\n" + json.dumps(report, indent=2, ensure_ascii=False))

    # 错误分析
    # 将 BIO 转为实体列表
    def bio_to_entities(label_seqs):
        entities_list = []
        for seq in label_seqs:
            entities = []
            current = None
            for label in seq:
                if label.startswith("B-"):
                    if current:
                        entities.append(current)
                    current = {"entity": "", "type": label[2:]}
                elif label.startswith("I-") and current:
                    pass  # 继续
                else:
                    if current:
                        entities.append(current)
                        current = None
            if current:
                entities.append(current)
            entities_list.append(entities)
        return entities_list

    pred_entities = bio_to_entities(all_preds)
    gold_entities = bio_to_entities(all_golds)

    analysis = error_analysis(pred_entities, gold_entities)
    logger.info("\n错误分析:")
    logger.info(f"  幻觉 (Hallucination): {analysis['hallucination']}")
    logger.info(f"  遗漏 (Miss): {analysis['miss']}")
    logger.info(f"  类型混淆: {analysis['type_confusion_count']}")
    logger.info(f"  边界错误: {analysis['boundary_error_count']}")

    # 保存分析结果
    save_path = "results/roberta/evaluation.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({
            "classification_report": report,
            "error_analysis": analysis,
        }, f, indent=2, ensure_ascii=False)
    logger.info(f"评估结果已保存到 {save_path}")


if __name__ == "__main__":
    evaluate()

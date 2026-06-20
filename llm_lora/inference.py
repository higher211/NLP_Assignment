"""
LoRA 模型推理与评估
=============================================
加载训练好的 LoRA 适配器，在测试集上评估。
=============================================
"""

import os
import sys
import json
import time
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from utils.metrics import parse_llm_response, compute_f1, error_analysis
from utils.convert_format import load_jsonl
from utils.logger import setup_logger

logger = setup_logger("LoRA-Infer")


class LoRAPredictor:
    """LoRA NER 预测器。"""

    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        lora_path: str = "results/lora/final",
    ):
        logger.info(f"加载基座模型: {base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            lora_path if os.path.exists(os.path.join(lora_path, "tokenizer_config.json"))
            else base_model_name,
            trust_remote_code=True,
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            device_map="cpu",
        )

        logger.info(f"加载 LoRA 适配器: {lora_path}")
        self.model = PeftModel.from_pretrained(base_model, lora_path)
        self.model.eval()

    def predict(self, text: str, max_new_tokens: int = 128) -> List[Dict]:
        """预测单条文本的实体。"""
        prompt = (
            f"<|im_start|>system\n你是一个命名实体识别系统。<|im_end|>\n"
            f"<|im_start|>user\n请抽取文本中所有命名实体，以JSON数组格式返回。\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                top_p=0.9,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )

        return parse_llm_response(response)


def evaluate(test_data: List[Dict], max_samples: int = 50):
    """在测试集上评估 LoRA 模型。"""
    predictor = LoRAPredictor()

    if max_samples:
        test_data = test_data[:max_samples]

    logger.info(f"评估 {len(test_data)} 条...")

    all_preds = []
    all_golds = [d.get("entities", []) for d in test_data]
    inference_times = []

    for i, item in enumerate(test_data):
        start = time.time()
        entities = predictor.predict(item["text"])
        elapsed = time.time() - start

        all_preds.append(entities)
        inference_times.append(elapsed)

        if (i + 1) % 10 == 0:
            logger.info(f"  已处理 {i+1}/{len(test_data)}")

    # F1
    metrics = compute_f1(all_preds, all_golds)
    logger.info(f"\nF1: {metrics['f1']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall: {metrics['recall']:.4f}")

    # 错误分析
    analysis = error_analysis(all_preds, all_golds)
    logger.info(f"\n错误分析:")
    logger.info(f"  幻觉: {analysis['hallucination']}")
    logger.info(f"  遗漏: {analysis['miss']}")
    logger.info(f"  类型混淆: {analysis['type_confusion_count']}")
    logger.info(f"  边界错误: {analysis['boundary_error_count']}")

    # 结果
    results = {
        "method": "LLM + LoRA",
        "samples": len(test_data),
        **metrics,
        "avg_inference_time_seconds": round(sum(inference_times) / len(inference_times), 2),
        "error_analysis": analysis,
    }

    os.makedirs("results", exist_ok=True)
    with open("results/lora_eval.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"结果已保存到 results/lora_eval.json")

    return results


def demo():
    """演示几个预测例子。"""
    predictor = LoRAPredictor()

    test_texts = [
        "张三在北京大学学习计算机科学",
        "腾讯在深圳发布了新款AI产品",
        "李明在人民日报社担任主编一职",
    ]

    for text in test_texts:
        entities = predictor.predict(text)
        print(f"\n文本: {text}")
        print(f"实体: {json.dumps(entities, ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "evaluate"], default="demo")
    args = parser.parse_args()

    if args.mode == "evaluate":
        test_data = load_jsonl("data/raw/test.jsonl")
        evaluate(test_data)
    else:
        demo()

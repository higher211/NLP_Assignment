"""
LLM Few-shot NER
=============================================
方法来源：Brown et al., 2020 — In-context learning
通过提供标注示例提升输出稳定性和准确率。

支持 k=1,3,5 对比实验。
=============================================
"""

import os
import sys
import json
import time
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_prompting.prompts import build_few_shot_prompt
from llm_prompting.zero_shot import APIPredictor, LocalCPUPredictor
from utils.metrics import parse_llm_response, compute_f1
from utils.convert_format import load_jsonl
from utils.logger import setup_logger

logger = setup_logger("Few-shot")


class FewShotPredictor:
    """Few-shot NER 预测器（包装 API 或本地模型）。"""

    def __init__(self, backend):
        self.backend = backend
        self.model_name = getattr(backend, "model_name", "unknown")

    def predict(self, text: str, k: int = 3) -> str:
        prompt = build_few_shot_prompt(text, k=k)
        return self.backend.predict_with_prompt(prompt)


def evaluate_few_shot(
    predict_fn,
    test_data: List[Dict],
    k: int = 3,
    max_samples: int = 50,
) -> Dict:
    """评估 Few-shot NER。"""
    if max_samples:
        test_data = test_data[:max_samples]

    logger.info(f"Few-shot (k={k}) 评估 {len(test_data)} 条...")

    all_preds = []
    all_golds = [d.get("entities", []) for d in test_data]
    valid_json_count = 0
    inference_times = []

    for i, item in enumerate(test_data):
        text = item["text"]

        # 构建 few-shot prompt 并直接发送（不经过 predictors 的 prompt 模板）
        prompt = build_few_shot_prompt(text, k=k)

        start = time.time()
        # 直接发完整 prompt 给模型
        response = predict_fn(prompt)
        elapsed = time.time() - start
        inference_times.append(elapsed)

        entities = parse_llm_response(response)
        all_preds.append(entities)

        if entities:
            valid_json_count += 1

        if (i + 1) % 10 == 0:
            logger.info(f"  已处理 {i+1}/{len(test_data)}")

    metrics = compute_f1(all_preds, all_golds)
    json_success = valid_json_count / len(test_data)
    avg_time = sum(inference_times) / len(inference_times)

    return {
        "method": f"LLM Few-shot (k={k})",
        "predictor": getattr(predict_fn, "model_name", "unknown"),
        "k": k,
        "samples": len(test_data),
        **metrics,
        "json_success_rate": round(json_success, 4),
        "avg_inference_time_seconds": round(avg_time, 2),
    }


def main():
    logger.info("=" * 50)
    logger.info("LLM Few-shot NER 实验")
    logger.info("=" * 50)

    # 加载数据
    test_data = load_jsonl("data/raw/test.jsonl")
    logger.info(f"测试集: {len(test_data)} 条")

    # 选择推理方式（predict_raw 直接发完整 prompt，不走内部 prompt 模板）
    use_local = input("使用本地CPU模型? (y/n, 默认n使用API): ").strip().lower() == "y"
    if use_local:
        predictor = LocalCPUPredictor()
        predict_fn = predictor.predict_raw
    else:
        model_name = input("输入API模型名 (默认 gpt-4o-mini): ").strip() or "gpt-4o-mini"
        predictor = APIPredictor(model_name=model_name)
        predict_fn = predictor.predict_raw

    # 测试不同 k 值
    for k in [1, 3, 5]:
        print(f"\n{'='*40}")
        results = evaluate_few_shot(predict_fn, test_data, k=k, max_samples=30)

        print(f"Few-shot (k={k}) 结果:")
        print(f"  F1: {results['f1']:.4f}")
        print(f"  Precision: {results['precision']:.4f}")
        print(f"  Recall: {results['recall']:.4f}")
        print(f"  JSON成功率: {results['json_success_rate']:.4f}")

        # 保存
        os.makedirs(f"results", exist_ok=True)
        with open(f"results/few_shot_k{k}.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存到 results/few_shot_k*.json")


if __name__ == "__main__":
    main()

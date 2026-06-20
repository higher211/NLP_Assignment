"""
LLM Zero-shot NER
=============================================
方法来源：Brown et al., 2020 — GPT-3 In-context learning
核心思想：不训练模型，只靠提示词让模型"学会任务"

你的硬件：Intel UHD Graphics 770（无 CUDA）
→ 使用 API 模式（推荐）或本地 CPU 推理小模型
=============================================
"""

import os
import sys
import json
import time
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_prompting.prompts import build_zero_shot_prompt
from utils.metrics import parse_llm_response, compute_f1, check_json_validity
from utils.convert_format import load_jsonl
from utils.logger import setup_logger

logger = setup_logger("Zero-shot")


# ==============================
# 1. API 推理（推荐，无需 GPU）
# ==============================

class APIPredictor:
    """通过 API 调用 LLM（支持 OpenAI / 任何兼容接口）。"""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model_name = model_name
        api_key = api_key or os.getenv("OPENAI_API_KEY", "sk-your-key-here")
        base_url = base_url or os.getenv("OPENAI_BASE_URL")

        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

    def predict(self, text: str) -> str:
        """使用 Zero-shot prompt 预测。"""
        return self.predict_raw(build_zero_shot_prompt(text))

    def predict_raw(self, prompt: str) -> str:
        """直接发送完整 prompt 给模型。"""
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": "你是一个命名实体识别系统，只输出 JSON。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=256,
        )
        return resp.choices[0].message.content.strip()


# ==============================
# 2. 本地 CPU 推理（超小模型）
# ==============================

class LocalCPUPredictor:
    """在 CPU 上运行超小模型进行推理。"""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        logger.info(f"加载模型: {model_name}")

        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype="auto",
            device_map="cpu",
        )

    def predict(self, text: str, max_new_tokens: int = 256) -> str:
        """使用 Zero-shot prompt 预测。"""
        return self.predict_raw(build_zero_shot_prompt(text), max_new_tokens)

    def predict_raw(self, prompt: str, max_new_tokens: int = 256) -> str:
        """直接发送完整 prompt 给模型。"""
        messages = [{"role": "user", "content": prompt}]
        input_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt")

        import torch
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                top_p=0.9,
                do_sample=False,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )
        return response.strip()


# ==============================
# 3. 批量评估
# ==============================

def evaluate_zero_shot(
    predictor,
    test_data: List[Dict],
    max_samples: int = 50,
) -> Dict:
    """
    在测试集上评估 Zero-shot NER 性能。
    
    Args:
        predictor: APIPredictor 或 LocalCPUPredictor 实例
        test_data: [{"text": ..., "entities": [...]}, ...]
        max_samples: 评估样本数（CPU 上建议 20-50）

    Returns:
        {"f1": ..., "precision": ..., "recall": ..., ...}
    """
    if max_samples:
        test_data = test_data[:max_samples]

    logger.info(f"评估 {len(test_data)} 条样本...")

    all_preds = []
    all_golds = [d.get("entities", []) for d in test_data]
    valid_json_count = 0
    inference_times = []

    for i, item in enumerate(test_data):
        text = item["text"]

        start = time.time()
        response = predictor.predict(text)
        elapsed = time.time() - start
        inference_times.append(elapsed)

        entities = parse_llm_response(response)
        all_preds.append(entities)

        if entities:
            valid_json_count += 1

        if (i + 1) % 10 == 0:
            logger.info(f"  已处理 {i+1}/{len(test_data)}")

    # 计算指标
    metrics = compute_f1(all_preds, all_golds)
    json_success = valid_json_count / len(test_data)
    avg_time = sum(inference_times) / len(inference_times)

    results = {
        "method": "LLM Zero-shot",
        "predictor": predictor.model_name,
        "samples": len(test_data),
        **metrics,
        "json_success_rate": round(json_success, 4),
        "avg_inference_time_seconds": round(avg_time, 2),
        "total_inference_time_seconds": round(sum(inference_times), 2),
    }

    return results


# ==============================
# 4. 主入口
# ==============================

def main():
    logger.info("=" * 50)
    logger.info("LLM Zero-shot NER 实验")
    logger.info("=" * 50)

    # 加载测试数据
    test_data = load_jsonl("data/raw/test.jsonl")
    logger.info(f"测试集: {len(test_data)} 条")

    # 选择推理方式（CPU → 默认 API）
    use_local = input("使用本地CPU模型? (y/n, 默认n使用API): ").strip().lower() == "y"

    if use_local:
        predictor = LocalCPUPredictor()
    else:
        model_name = input("输入API模型名 (默认 gpt-4o-mini): ").strip() or "gpt-4o-mini"
        predictor = APIPredictor(model_name=model_name)

    # 评估
    results = evaluate_zero_shot(predictor, test_data, max_samples=30)

    # 打印结果
    print("\n" + "=" * 50)
    print("Zero-shot 结果")
    print("=" * 50)
    for k, v in results.items():
        print(f"  {k}: {v}")

    # 保存
    os.makedirs("results", exist_ok=True)
    with open("results/zero_shot.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到 results/zero_shot.json")


if __name__ == "__main__":
    main()

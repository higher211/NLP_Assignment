"""
本地 CPU 版 LLM NER 实验（替代 API 方案）
==========================================
使用 Qwen2.5-0.5B-Instruct 在本地 CPU 运行。
约 10-20 秒/条，100 条约 20-30 分钟。

用法:
  python run_llm_local.py
==========================================
"""

import os
import sys
import json
import re
import time
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 抑制 HF 警告
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


# ==============================
# 1. Prompt 模板（已转义 {{}}）
# ==============================

ZERO_SHOT_PROMPT = """你是一个命名实体识别系统。

任务：从文本中抽取所有命名实体。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

严格输出 JSON（不要有任何解释文字）：

[
  {{"entity": "实体文本", "type": "实体类别"}}
]

如果没有实体，返回 []

文本：
{text}"""

FEW_SHOT_PROMPT = """你是一个命名实体识别系统。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

输出格式：
[
  {{"entity": "实体文本", "type": "实体类别"}}
]

示例：
文本：张三在北京大学学习
输出：[{{"entity": "张三", "type": "name"}}, {{"entity": "北京大学", "type": "organization"}}]

文本：腾讯在深圳发布产品
输出：[{{"entity": "腾讯", "type": "company"}}, {{"entity": "深圳", "type": "address"}}]

{examples}

文本：
{text}"""


def build_zero_shot(text: str) -> str:
    return ZERO_SHOT_PROMPT.format(text=text)


def build_few_shot(text: str, k: int = 3) -> str:
    extra = ""
    if k >= 3:
        extra = "文本：李明在人民日报社担任主编\n输出：[{{\"entity\": \"李明\", \"type\": \"name\"}}, {{\"entity\": \"人民日报社\", \"type\": \"organization\"}}, {{\"entity\": \"主编\", \"type\": \"position\"}}]"
    return FEW_SHOT_PROMPT.format(examples=extra, text=text)


# ==============================
# 2. JSON 解析器
# ==============================

def parse_entities(text: str) -> List[Dict]:
    if not text:
        return []
    m = re.search(r'```(?:json)?\s*\n?(\[.*?\])\n?\s*```', text, re.DOTALL)
    if m:
        text = m.group(1)
    m = re.search(r'(\[.*\])', text, re.DOTALL)
    if not m:
        return []
    try:
        entities = json.loads(m.group(1))
        if not isinstance(entities, list):
            return []
        return [
            {"entity": str(e.get("entity", "")).strip(), "type": str(e.get("type", "")).strip()}
            for e in entities if isinstance(e, dict) and e.get("entity") and e.get("type")
        ]
    except:
        return []


# ==============================
# 3. F1 计算
# ==============================

def compute_f1(preds: List[List[Dict]], golds: List[List[Dict]]) -> Dict:
    tp = fp = fn = 0
    for p, g in zip(preds, golds):
        ps = set((e["entity"], e["type"]) for e in p)
        gs = set((e["entity"], e["type"]) for e in g)
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    return {"f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4)}


# ==============================
# 4. 主程序
# ==============================

def main():
    print("=" * 55)
    print("🖥  本地 CPU 版 LLM NER 实验")
    print("   模型: Qwen2.5-0.5B-Instruct")
    print("=" * 55)

    # 加载模型
    print("\n📥 加载模型...")
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, trust_remote_code=True, device_map="cpu"
    )
    print(f"✅ 模型加载完成 ({time.time()-t0:.1f}s)")

    # 加载数据
    data_path = "data/raw/test.jsonl"
    if not os.path.exists(data_path):
        print(f"❌ 数据文件不存在: {data_path}")
        return

    with open(data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line) for line in f if line.strip()]

    n = min(100, len(all_data))
    test_data = all_data[:n]
    print(f"📄 测试集: {n} 条")

    # 实验配置
    experiments = [
        ("Zero-shot", lambda t: build_zero_shot(t)),
        ("Few-shot k=1", lambda t: build_few_shot(t, 1)),
        ("Few-shot k=3", lambda t: build_few_shot(t, 3)),
    ]

    all_results = []

    for exp_name, prompt_fn in experiments:
        print(f"\n{'='*50}")
        print(f"🔬 {exp_name}")
        print(f"{'='*50}")

        preds = []
        golds = [d.get("entities", []) for d in test_data]
        valid_json = 0
        times = []

        for i, item in enumerate(test_data):
            text = item["text"]
            prompt = prompt_fn(text)

            # 推理
            messages = [{"role": "user", "content": prompt}]
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(input_text, return_tensors="pt")

            t0 = time.time()
            import torch
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    do_sample=False,
                )
            elapsed = time.time() - t0
            times.append(elapsed)

            response = tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )

            entities = parse_entities(response)
            preds.append(entities)
            if entities:
                valid_json += 1

            if (i + 1) % 5 == 0:
                avg = sum(times) / len(times)
                remaining = avg * (n - i - 1)
                print(f"  [{i+1}/{n}] {avg:.1f}s/条, 预计剩余: {remaining/60:.0f}分")

        # 结果
        metrics = compute_f1(preds, golds)
        json_rate = valid_json / n
        avg_time = sum(times) / len(times)

        result = {
            "method": exp_name,
            "model": "Qwen2.5-0.5B-Instruct",
            "samples": n,
            **metrics,
            "json_success_rate": round(json_rate, 4),
            "avg_time_s": round(avg_time, 2),
            "total_time_s": round(sum(times), 2),
        }
        all_results.append(result)

        print(f"\n📊 {exp_name} 结果:")
        print(f"  F1:        {result['f1']:.4f}")
        print(f"  Precision: {result['precision']:.4f}")
        print(f"  Recall:    {result['recall']:.4f}")
        print(f"  JSON率:    {result['json_success_rate']:.2%}")
        print(f"  平均耗时:  {result['avg_time_s']:.1f}s")

    # 对比
    print("\n\n" + "=" * 60)
    print("📊  实验结果对比")
    print("=" * 60)
    print(f"{'方法':<20} {'F1':<10} {'Precision':<12} {'Recall':<10} {'JSON%':<8} {'耗时':<10}")
    print("-" * 60)
    for r in all_results:
        print(f"{r['method']:<20} {r['f1']:<10.4f} {r['precision']:<12.4f} {r['recall']:<10.4f} {r['json_success_rate']:<8.2%} {r['avg_time_s']:<10.1f}s")
    print("=" * 60)

    # 保存
    os.makedirs("results", exist_ok=True)
    with open("results/llm_local_results.json", "w", encoding="utf-8") as f:
        json.dump({"model": "Qwen2.5-0.5B-Instruct", "experiments": all_results}, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 结果已保存到 results/llm_local_results.json")


if __name__ == "__main__":
    main()

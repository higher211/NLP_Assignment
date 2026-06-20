"""
LLM NER 实验一键运行脚本
==========================================
运行此脚本需要设置 OPENAI_API_KEY 环境变量。

用法:
  set OPENAI_API_KEY=sk-your-key-here
  python run_all_llm.py

这将依次运行:
  1. Zero-shot (测试集前30条)
  2. Few-shot k=1,3,5 (测试集前30条)
  3. 输出对比结果到 results/ 目录
==========================================
"""

import os
import sys
import json
import re
import time
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ==============================
# 1. API 调用
# ==============================

class LLMClient:
    """OpenAI 兼容 API 客户端，temperature=0 确保稳定输出。"""

    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")
        if not api_key:
            print("\n❌ 未设置 OPENAI_API_KEY 环境变量！")
            print("请运行: set OPENAI_API_KEY=sk-your-key-here")
            sys.exit(1)
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def chat(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,    # 防崩：确定性输出
            top_p=1,          # 防崩
            max_tokens=256,
        )
        return resp.choices[0].message.content.strip()


# ==============================
# 2. Prompt 模板（优化版）
# ==============================

ZERO_SHOT_PROMPT = """你是一个命名实体识别系统。

任务：从文本中抽取所有命名实体，按类别分类。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

严格输出 JSON 数组（不要有任何解释文字）：

[
  {{"entity": "实体文本", "type": "实体类别"}}
]

如果没有实体，返回 []

文本：
{text}"""

FEW_SHOT_EXAMPLES = [
    {"text": "张三在北京大学学习计算机科学", "output": '[{"entity": "张三", "type": "name"}, {"entity": "北京大学", "type": "organization"}]'},
    {"text": "腾讯在深圳发布了新款AI产品", "output": '[{"entity": "腾讯", "type": "company"}, {"entity": "深圳", "type": "address"}]'},
    {"text": "故宫博物院位于北京市中心", "output": '[{"entity": "故宫博物院", "type": "organization"}, {"entity": "北京市", "type": "address"}]'},
]

FEW_SHOT_PROMPT = """你是一个命名实体识别系统。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

输出格式：
[
  {{"entity": "实体文本", "type": "实体类别"}}
]

示例：
{examples}

文本：
{text}"""


def build_few_shot(text: str, k: int = 3) -> str:
    examples = "\n\n".join(
        f"文本：{ex['text']}\n输出：{ex['output']}"
        for ex in FEW_SHOT_EXAMPLES[:k]
    )
    return FEW_SHOT_PROMPT.format(examples=examples, text=text)


# ==============================
# 3. JSON 解析器（防崩版）
# ==============================

def parse_entities(text: str) -> List[Dict]:
    """从 LLM 回复中安全解析实体列表，任何异常都返回空列表。"""
    if not text:
        return []

    # 尝试 Markdown 代码块
    m = re.search(r'```(?:json)?\s*\n?(\[.*?\])\n?\s*```', text, re.DOTALL)
    if m:
        text = m.group(1)

    # 尝试提取 JSON 数组
    m = re.search(r'(\[.*\])', text, re.DOTALL)
    if not m:
        return []

    try:
        entities = json.loads(m.group(1))
        if not isinstance(entities, list):
            return []
        return [
            {"entity": str(e.get("entity", "")).strip(), "type": str(e.get("type", "")).strip()}
            for e in entities
            if isinstance(e, dict) and e.get("entity") and e.get("type")
        ]
    except (json.JSONDecodeError, Exception):
        return []


# ==============================
# 4. 统一 F1 计算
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
# 5. 加载测试数据
# ==============================

def load_test_data(path: str = "data/raw/test.jsonl", max_n: int = 30) -> List[Dict]:
    if not os.path.exists(path):
        # 尝试备用路径
        alt_path = os.path.join(os.path.dirname(__file__), path)
        if not os.path.exists(alt_path):
            print(f"❌ 数据文件不存在: {path}")
            print("请先运行数据下载: python -c \"from utils.convert_format import download_cluener; download_cluener()\"")
            sys.exit(1)
        path = alt_path

    with open(path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    return data[:max_n]


# ==============================
# 6. 运行实验
# ==============================

def run_experiment(name: str, prompt_fn, test_data: List[Dict], client: LLMClient, **kwargs) -> Dict:
    """运行单一实验并返回结果。"""
    print(f"\n{'='*50}")
    print(f"🔬 {name}")
    print(f"{'='*50}")

    all_preds = []
    all_golds = [d.get("entities", []) for d in test_data]
    valid_json = 0
    times = []

    for i, item in enumerate(test_data):
        text = item["text"]
        prompt = prompt_fn(text, **kwargs) if callable(prompt_fn) else prompt_fn.format(text=text)

        t0 = time.time()
        response = client.chat(prompt)
        elapsed = time.time() - t0
        times.append(elapsed)

        entities = parse_entities(response)
        all_preds.append(entities)

        if entities:
            valid_json += 1

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(test_data)}] avg: {sum(times)/len(times):.1f}s/条")

    # 计算指标
    metrics = compute_f1(all_preds, all_golds)
    json_rate = valid_json / len(test_data)
    avg_time = sum(times) / len(times)

    result = {
        "method": name,
        "model": client.model,
        "samples": len(test_data),
        **metrics,
        "json_success_rate": round(json_rate, 4),
        "avg_time_per_sample_s": round(avg_time, 2),
        "total_time_s": round(sum(times), 2),
    }

    # 打印
    print(f"\n📊 {name} 结果:")
    print(f"  F1:        {result['f1']:.4f}")
    print(f"  Precision: {result['precision']:.4f}")
    print(f"  Recall:    {result['recall']:.4f}")
    print(f"  JSON成功率: {result['json_success_rate']:.2%}")
    print(f"  平均耗时:   {result['avg_time_per_sample_s']:.1f}s/条")

    return result


def print_comparison(results: List[Dict]):
    """打印对比表格。"""
    print("\n\n" + "=" * 70)
    print("📊  LLM 实验对比汇总")
    print("=" * 70)
    print(f"{'方法':<25} {'F1':<8} {'Precision':<10} {'Recall':<10} {'JSON%':<8} {'耗时/条':<10}")
    print("-" * 70)
    for r in results:
        print(f"{r['method']:<25} {r['f1']:<8.4f} {r['precision']:<10.4f} {r['recall']:<10.4f} {r['json_success_rate']:<8.2%} {r['avg_time_per_sample_s']:<10.1f}s")
    print("=" * 70)


# ==============================
# 7. 主入口
# ==============================

def main():
    print("=" * 50)
    print("🤖 LLM NER 实验 — 一键运行")
    print("=" * 50)

    # 检查 API Key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  未设置 OPENAI_API_KEY")
        key = input("请输入你的 API Key (或直接回车退出): ").strip()
        if key:
            os.environ["OPENAI_API_KEY"] = key
        else:
            print("❌ 退出。请设置环境变量后重试。")
            sys.exit(1)

    # 选择模型
    model = input("\n选择模型 (默认 gpt-4o-mini): ").strip() or "gpt-4o-mini"
    client = LLMClient(model)

    # 加载数据
    n = input("测试样本数 (默认 30): ").strip()
    n = int(n) if n.isdigit() else 30
    test_data = load_test_data(max_n=n)
    print(f"📄 加载测试集: {len(test_data)} 条")

    # 运行实验
    all_results = []

    # 1. Zero-shot
    all_results.append(run_experiment(
        "LLM Zero-shot",
        lambda text: ZERO_SHOT_PROMPT.format(text=text),
        test_data, client,
    ))

    # 2. Few-shot k=1,3,5
    for k in [1, 3, 5]:
        all_results.append(run_experiment(
            f"LLM Few-shot (k={k})",
            lambda text, k=k: build_few_shot(text, k),
            test_data, client,
        ))

    # 对比表格
    print_comparison(all_results)

    # 保存结果
    os.makedirs("results", exist_ok=True)
    summary = {
        "model": model,
        "test_samples": n,
        "experiments": all_results,
    }
    with open("results/llm_all_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 全部结果已保存到 results/llm_all_results.json")
    print(f"   可查看: type results/llm_all_results.json")

    # 提示下一步
    print(f"\n{'='*50}")
    print("📋 下一步建议")
    print(f"{'='*50}")
    print("1. 检查 RoBERTa 训练状态:")
    print("   RoBERTa 训练结束后，查看: cat results/roberta/roberta.json")
    print("2. 在 Colab 上运行 LoRA:")
    print("   打开 llm_lora/lora_colab.ipynb → 上传 Colab → T4 GPU → 运行")
    print("3. 汇总所有实验:")
    print("   运行: python eval/compare_all.py")


if __name__ == "__main__":
    main()

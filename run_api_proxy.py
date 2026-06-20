"""
第三方 API 代理版 LLM NER 实验
==========================================
使用 Responses API (apibridge012.online)
模型: gpt-5.5
==========================================
"""

import os, sys, json, re, time, requests
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

API_KEY = "sk-6106f85ba3f7b0a12cc91ad33c1b271de06cbff44d8e36d2cbfdab5c334c07aa"
BASE_URL = "https://apibridge012.online/v1/responses"
MODEL = "gpt-5.5"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# ==============================
# 1. Prompt 模板（双花括号转义）
# ==============================

ZERO_SHOT_PROMPT = """你是一个命名实体识别系统。

任务：从文本中抽取所有命名实体。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

严格输出 JSON 数组，不要有任何解释文字：

[
  {{"entity": "实体文本", "type": "实体类别"}}
]

如果没有实体，返回 []

文本：
{text}"""

FEW_SHOT_EXAMPLES = """文本：张三在北京大学学习计算机科学
输出：[{{"entity": "张三", "type": "name"}}, {{"entity": "北京大学", "type": "organization"}}]

文本：腾讯在深圳发布了新款AI产品
输出：[{{"entity": "腾讯", "type": "company"}}, {{"entity": "深圳", "type": "address"}}]"""

FEW_SHOT_PROMPT = """你是一个命名实体识别系统。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

输出 JSON 数组：

[
  {{"entity": "实体文本", "type": "实体类别"}}
]

示例：
{examples}

文本：
{text}"""


def build_zero_shot(text: str) -> str:
    return ZERO_SHOT_PROMPT.format(text=text)


def build_few_shot(text: str, k: int = 3) -> str:
    extra = ""
    if k >= 3:
        extra = "\n\n文本：李明在人民日报社担任主编\n输出：[{{\"entity\": \"李明\", \"type\": \"name\"}}, {{\"entity\": \"人民日报社\", \"type\": \"organization\"}}, {{\"entity\": \"主编\", \"type\": \"position\"}}]"
    return FEW_SHOT_PROMPT.format(examples=FEW_SHOT_EXAMPLES + extra, text=text)


# ==============================
# 2. Responses API 调用
# ==============================

def call_api(prompt: str) -> str:
    """通过 Responses API 调用模型。"""
    data = {
        "model": MODEL,
        "input": [{"role": "user", "content": prompt}],
        "max_output_tokens": 256,
    }
    try:
        resp = requests.post(BASE_URL, headers=HEADERS, json=data, timeout=120)
        if resp.status_code != 200:
            return f"ERROR: {resp.status_code}"
        result = resp.json()
        for item in result.get("output", []):
            if item.get("type") == "message":
                for content in item.get("content", []):
                    if content.get("type") == "output_text":
                        return content.get("text", "")
    except Exception as e:
        return f"ERROR: {e}"
    return ""


# ==============================
# 3. JSON 解析器
# ==============================

def parse_entities(text: str) -> List[Dict]:
    """解析多种格式的实体输出。"""
    if not text or text.startswith("ERROR"):
        return []

    # 提取 JSON（支持 ```json 代码块）
    m = re.search(r'```(?:json)?\s*\n?(\{.*?\}|\[.*?\])\n?\s*```', text, re.DOTALL)
    if m:
        text = m.group(1)

    # 尝试解析 JSON
    try:
        data = json.loads(text)
    except:
        # 尝试提取 JSON 对象/数组
        m = re.search(r'(\{.*\}|\[.*\])', text, re.DOTALL)
        if not m:
            return []
        try:
            data = json.loads(m.group(1))
        except:
            return []

    # 格式1: [{"entity": "...", "type": "..."}]
    if isinstance(data, list):
        entities = []
        for e in data:
            if isinstance(e, dict):
                ent = str(e.get("entity") or e.get("text") or e.get("name") or "").strip()
                typ = str(e.get("type") or e.get("label") or e.get("category") or "").strip()
                # 标准化类型名（PERSON -> name, ORG -> organization 等）
                type_map = {"PERSON": "name", "ORG": "organization", "GPE": "address",
                           "LOC": "address", "DATE": "scene", "EVENT": "game",
                           "PRODUCT": "company", "WORK_OF_ART": "movie"}
                typ = type_map.get(typ.upper(), typ)
                if ent and typ:
                    entities.append({"entity": ent, "type": typ})
        return entities

    # 格式2: {"entities": [...], "results": [...]}
    if isinstance(data, dict):
        for key in ["entities", "results", "predictions"]:
            items = data.get(key, [])
            if isinstance(items, list):
                entities = []
                for e in items:
                    if isinstance(e, dict):
                        ent = str(e.get("entity") or e.get("text") or e.get("name") or "").strip()
                        typ = str(e.get("type") or e.get("label") or e.get("category") or "").strip()
                        type_map = {"PERSON": "name", "ORG": "organization", "GPE": "address",
                                   "LOC": "address", "DATE": "scene", "EVENT": "game",
                                   "PRODUCT": "company", "WORK_OF_ART": "movie"}
                        typ = type_map.get(typ.upper(), typ)
                        if ent and typ:
                            entities.append({"entity": ent, "type": typ})
                if entities:
                    return entities

    return []


# ==============================
# 4. F1 计算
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
# 5. 主程序
# ==============================

def main():
    print("=" * 55)
    print(f"🤖 API Proxy NER 实验")
    print(f"   模型: {MODEL}")
    print(f"   接口: {BASE_URL}")
    print("=" * 55)

    # 加载数据
    data_path = "data/raw/test.jsonl"
    if not os.path.exists(data_path):
        print(f"❌ 数据文件不存在: {data_path}")
        return

    with open(data_path, "r", encoding="utf-8") as f:
        all_data = [json.loads(line) for line in f if line.strip()]

    n = min(100, len(all_data))  # 跑100条
    test_data = all_data[:n]
    print(f"📄 测试集: {n} 条")

    # 实验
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

            t0 = time.time()
            response = call_api(prompt)
            elapsed = time.time() - t0
            times.append(elapsed)

            entities = parse_entities(response)
            preds.append(entities)
            if entities:
                valid_json += 1

            if (i + 1) % 2 == 0 or i == 0:
                avg = sum(times) / len(times)
                remaining = avg * (n - i - 1)
                print(f"  [{i+1}/{n}] {avg:.2f}s/条, 当前耗时: {elapsed:.1f}s, 剩余: {remaining/60:.1f}分")

        metrics = compute_f1(preds, golds)
        json_rate = valid_json / n
        avg_time = sum(times) / len(times)

        result = {
            "method": exp_name,
            "model": MODEL,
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
        print(f"  平均耗时:  {result['avg_time_s']:.2f}s")

    # 对比
    print("\n\n" + "=" * 60)
    print("📊  实验结果对比")
    print("=" * 60)
    print(f"{'方法':<20} {'F1':<10} {'Precision':<12} {'Recall':<10} {'JSON%':<8} {'耗时':<10}")
    print("-" * 60)
    for r in all_results:
        print(f"{r['method']:<20} {r['f1']:<10.4f} {r['precision']:<12.4f} {r['recall']:<10.4f} {r['json_success_rate']:<8.2%} {r['avg_time_s']:<10.2f}s")
    print("=" * 60)

    # 保存
    os.makedirs("results", exist_ok=True)
    filepath = "results/llm_api_proxy_results.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL, "experiments": all_results}, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 结果已保存到 {filepath}")


if __name__ == "__main__":
    main()

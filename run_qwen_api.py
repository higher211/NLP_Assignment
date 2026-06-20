"""
通过 API 运行 Qwen2.5-7B Zero-shot / Few-shot 评估
===================================================
支持任何 OpenAI 兼容接口（硅基流动 / OpenRouter / 阿里百炼等）

使用方式：
  1. 注册 https://cloud.siliconflow.cn（免费送额度）
  2. 复制 API Key
  3. 运行：

     set SILICONFLOW_KEY=sk-你的key
     python run_qwen_api.py

  或直接修改下方 API_KEY 和 BASE_URL

===================================================
"""

import os, sys, json, re, time
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ==============================
# 配置区 ── 按需修改
# ==============================

# --- 选项 A：硅基流动（推荐，免费送额度）---
# 注册: https://cloud.siliconflow.cn
# 模型列表: https://docs.siliconflow.cn/docs/model-list
# ==============================
# API 配置 ── 选择一个可用的
# ==============================

# --- 选项 1：用你已有的 API 代理（之前跑 gpt-5.5 的那个）---
# 如果它支持 Qwen，优先用这个
# API_KEY = os.getenv("API_PROXY_KEY", "sk-6106f85ba3f7b0a12cc91ad33c1b271de06cbff44d8e36d2cbfdab5c334c07aa")
# BASE_URL = "https://apibridge012.online/v1/chat/completions"
# MODEL = "Qwen/Qwen2.5-7B-Instruct"

# --- 选项 2：阿里百炼（通义千问官方 API，推荐）---
API_KEY = os.getenv("DASHSCOPE_KEY", "sk-ws-H.RPHMRHE.n8qt.MEUCIGREfg3LKtk-Fbgmr71tT0mP8qvKCWXiSxjn4dtO6wPVAiEAw1ANtlD1QeJNx2BpOwyzk5JeAZJZbAsQfUDoazGIqKQ")
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# 可用模型：qwen-turbo / qwen-plus / qwen-max（qwen2.5-7b-instruct 需额外开通）
MODEL = "qwen-plus"

# --- 选项 B：阿里百炼（通义千问官方）---
# 注册: https://bailian.console.aliyun.com
# API_KEY = os.getenv("DASHSCOPE_KEY", "sk-你的key")
# BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
# MODEL = "qwen2.5-7b-instruct"

# --- 选项 C：OpenRouter ---
# 注册: https://openrouter.ai
# API_KEY = os.getenv("OPENROUTER_KEY", "sk-你的key")
# BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
# MODEL = "qwen/qwen-2.5-7b-instruct"

# ==============================
# Prompt 模板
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

FEW_SHOT_EXAMPLES = [
    {"text": "张三在北京大学学习计算机科学",
     "output": '[{"entity": "张三", "type": "name"}, {"entity": "北京大学", "type": "organization"}]'},
    {"text": "腾讯在深圳发布了新款AI产品",
     "output": '[{"entity": "腾讯", "type": "company"}, {"entity": "深圳", "type": "address"}]'},
    {"text": "故宫博物院位于北京市中心",
     "output": '[{"entity": "故宫博物院", "type": "organization"}, {"entity": "北京市", "type": "address"}]'},
    {"text": "李明在人民日报社担任主编",
     "output": '[{"entity": "李明", "type": "name"}, {"entity": "人民日报社", "type": "organization"}, {"entity": "主编", "type": "position"}]'},
    {"text": "周杰伦演唱了电影《不能说的秘密》主题曲",
     "output": '[{"entity": "周杰伦", "type": "name"}, {"entity": "《不能说的秘密》", "type": "movie"}]'},
]

FEW_SHOT_PROMPT = """你是一个命名实体识别系统。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

输出格式（JSON 数组）：
[
  {{"entity": "实体文本", "type": "实体类别"}}
]

示例：
{examples}

文本：
{text}"""


def build_few_shot(text: str, k: int = 3) -> str:
    """构建 Few-shot prompt，k 为示例数量。"""
    examples = FEW_SHOT_EXAMPLES[:k]
    example_strs = []
    for ex in examples:
        example_strs.append(f"文本：{ex['text']}\n输出：{ex['output']}")
    return FEW_SHOT_PROMPT.format(examples="\n\n".join(example_strs), text=text)


# ==============================
# API 调用
# ==============================

def call_api(prompt: str, api_key: str = None, base_url: str = None, model: str = None,
             max_retries: int = 3) -> str:
    """调用 OpenAI 兼容 API。"""
    api_key = api_key or API_KEY
    base_url = base_url or BASE_URL
    model = model or MODEL

    if not api_key or api_key.startswith("sk-你的"):
        return "ERROR: 请先设置 API Key"

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=base_url)

        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=256,
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # 退避重试
                else:
                    return f"ERROR: {e}"
    except ImportError:
        return "ERROR: 请先安装 openai: pip install openai"


# ==============================
# 解析 & 评估
# ==============================

def parse_entities(text: str) -> List[Dict]:
    """从 LLM 回复解析实体列表（支持多种输出格式）。"""
    if not text or text.startswith("ERROR"):
        return []

    def extract_entities_from_list(lst):
        """从列表字典中提取标准化的实体，支持中英文多种字段名。"""
        result = []
        for e in lst:
            if not isinstance(e, dict):
                continue
            # 支持中英文多种字段名
            ent = (
                e.get("entity") or e.get("name") or e.get("text") or
                e.get("名称") or e.get("实体") or e.get("实体文本") or ""
            )
            typ = (
                e.get("type") or e.get("label") or e.get("category") or
                e.get("类型") or e.get("类别") or ""
            )
            ent = str(ent).strip().strip('"').strip("'")
            typ = str(typ).strip().strip('"').strip("'")
            # 类型名映射（中文→英文, 英文大小写统一）
            type_map = {
                "人名": "name", "name": "name",
                "公司": "company", "company": "company",
                "地址": "address", "address": "address",
                "游戏": "game", "game": "game",
                "政府": "government", "government": "government",
                "电影": "movie", "movie": "movie",
                "组织": "organization", "organization": "organization",
                "职位": "position", "position": "position",
                "场景": "scene", "scene": "scene",
                "书籍": "book", "book": "book",
                "PERSON": "name", "ORG": "organization",
                "GPE": "address", "LOC": "address",
            }
            typ = type_map.get(typ, typ)
            if ent and typ:
                result.append({"entity": ent, "type": typ})
        return result

    # 1) 尝试 Markdown 代码块
    m = re.search(r'```(?:json)?\s*\n?(\[.*?\])\n?\s*```', text, re.DOTALL)
    if m:
        text = m.group(1)

    # 2) 尝试提取所有 JSON 数组（可能有多个）
    all_arrays = re.findall(r'\[(.*?)\]', text, re.DOTALL)

    best_result = []
    for array_content in all_arrays:
        # 尝试修复常见问题：尾随逗号、多余引号等
        cleaned = array_content.strip()
        # 尝试直接解析
        for json_str in [f'[{cleaned}]', array_content if array_content.startswith('[') else f'[{cleaned}]']:
            try:
                json_str = json_str.strip()
                # 修复常见 JSON 错误
                json_str = re.sub(r',\s*\}', '}', json_str)  # 删除尾随逗号
                json_str = re.sub(r',\s*\]', ']', json_str)  # 删除数组尾随逗号
                data = json.loads(json_str)
                if isinstance(data, list):
                    result = extract_entities_from_list(data)
                    if len(result) > len(best_result):
                        best_result = result
            except:
                continue

    if best_result:
        return best_result

    # 3) 尝试逐行解析（模型可能每行输出一条 JSON）
    for line in text.split('\n'):
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                d = json.loads(line)
                if isinstance(d, dict):
                    result = extract_entities_from_list([d])
                    if result:
                        best_result.extend(result)
            except:
                continue
        elif line.startswith('[') and line.endswith(']'):
            try:
                d = json.loads(line)
                if isinstance(d, list):
                    result = extract_entities_from_list(d)
                    if result:
                        best_result = result
            except:
                continue

    return best_result


def compute_f1(preds: List[List[Dict]], golds: List[List[Dict]]) -> Dict:
    """实体级 F1 计算。"""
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
# 评估函数
# ==============================

def evaluate(method: str, test_data: List[Dict], golds: List[List[Dict]],
             k: Optional[int] = None) -> Dict:
    """运行一种评估方法（Zero-shot 或 Few-shot k=?）。"""
    print(f"\n{'='*50}")
    print(f"📝 {method}")
    print(f"{'='*50}")

    preds = []
    valid_json = 0
    times = []

    for i, item in enumerate(test_data):
        text = item["text"]

        # 构建 prompt
        if k:
            prompt = build_few_shot(text, k=k)
        else:
            prompt = ZERO_SHOT_PROMPT.format(text=text)

        # 调用 API
        t0 = time.time()
        response = call_api(prompt)
        elapsed = time.time() - t0
        times.append(elapsed)

        # 解析
        ents = parse_entities(response)
        preds.append(ents)
        if ents:
            valid_json += 1
        elif i == 0:
            # 打印第一条问题的原始响应，帮助调试
            print(f"\n  ⚠️ 第一条解析失败！原始响应 (前200字符):")
            print(f"  >>> {response[:200]}")
            print(f"  >>> (完整长度: {len(response)} 字符)")

        if (i + 1) % 10 == 0:
            avg = sum(times) / len(times)
            json_rate = valid_json / (i + 1)
            print(f"  [{i+1}/{len(test_data)}] {avg:.2f}s/条, JSON率: {json_rate:.0%}")

    # 计算指标
    metrics = compute_f1(preds, golds)
    json_success = valid_json / len(test_data)
    avg_time = sum(times) / len(times)

    method_name = f"Few-shot k={k}" if k else "Zero-shot"
    print(f"\n📊 {method_name}:")
    print(f"  F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}")
    print(f"  JSON有效={valid_json}/{len(test_data)} ({json_success:.0%}), 平均 {avg_time:.2f}s/条")

    return {
        "method": method_name,
        "model": MODEL,
        "samples": len(test_data),
        "f1": metrics["f1"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "json_success_rate": round(json_success, 4),
        "avg_time_s": round(avg_time, 2),
        "total_time_s": round(sum(times), 2),
    }


# ==============================
# 主入口
# ==============================

def main():
    print("=" * 55)
    print(f"🤖 Qwen2.5-7B API NER 评估")
    print(f"   模型: {MODEL}")
    print(f"   接口: {BASE_URL}")
    print("=" * 55)

    # 检查 API Key
    if not API_KEY or API_KEY.startswith("sk-你的key"):
        print("\n❌ 请先设置 API Key！")
        print()
        print("   推荐：硅基流动 (https://cloud.siliconflow.cn)")
        print("   注册后获取免费 API Key，然后运行：")
        print()
        print("   set SILICONFLOW_KEY=sk-你的key")
        print("   python run_qwen_api.py")
        print()
        print("   或直接修改本文件开头的 API_KEY 变量。")
        return

    # 检查依赖
    try:
        import openai
    except ImportError:
        print("\n❌ 缺少 openai 包，正在安装...")
        os.system("pip install openai")
        print("✅ 安装完成，请重新运行。")
        return

    # 加载测试数据
    data_path = "data/raw/test.jsonl"
    if not os.path.exists(data_path):
        # 尝试其他路径
        data_path = "data/test.jsonl"
    if not os.path.exists(data_path):
        print(f"\n❌ 找不到测试数据！请先运行数据准备脚本。")
        return

    with open(data_path, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    # 用 100 条评估
    test_data = test_data[:100]
    golds = [d.get("entities", []) for d in test_data]
    print(f"\n📁 测试集: {len(test_data)} 条")

    # 运行实验
    experiments = []

    # 1. Zero-shot
    exp1 = evaluate("Zero-shot 评估", test_data, golds)
    experiments.append(exp1)
    time.sleep(1)  # 请求间隔

    # 2. Few-shot k=1
    exp2 = evaluate("Few-shot k=1 评估", test_data, golds, k=1)
    experiments.append(exp2)
    time.sleep(1)

    # 3. Few-shot k=3
    exp3 = evaluate("Few-shot k=3 评估", test_data, golds, k=3)
    experiments.append(exp3)
    time.sleep(1)

    # 4. Few-shot k=5
    exp4 = evaluate("Few-shot k=5 评估", test_data, golds, k=5)
    experiments.append(exp4)

    # ==============================
    # 汇总结果
    # ==============================
    print("\n" + "=" * 55)
    print(f"📊  Qwen2.5-7B CLUENER2020 结果")
    print("=" * 55)
    print(f"{'方法':<20} {'F1':<10} {'Precision':<12} {'Recall':<10} {'JSON%':<8}")
    print("-" * 55)
    for exp in experiments:
        print(f"{exp['method']:<20} {exp['f1']:<10.4f} {exp['precision']:<12.4f} "
              f"{exp['recall']:<10.4f} {exp['json_success_rate']:<8.2%}")
    print("=" * 55)

    # 保存结果
    output = {
        "model": MODEL,
        "api_base": BASE_URL,
        "experiments": experiments,
    }

    output_path = "results/qwen_api_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n✅ 结果已保存: {output_path}")


if __name__ == "__main__":
    main()

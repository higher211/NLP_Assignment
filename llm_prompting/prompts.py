"""
Prompt 模板
=============================================
Zero-shot 和 Few-shot 的 NER prompt 定义。
=============================================
"""

# ==============================
# 实体类别描述
# ==============================

ENTITY_TYPES_DESC = """
- name（人名）
- company（公司）
- address（地址）
- game（游戏）
- government（政府）
- movie（电影）
- organization（组织）
- position（职位）
- scene（场景）
"""

# ==============================
# Zero-shot Prompt
# ==============================

ZERO_SHOT_PROMPT = """你是一个中文命名实体识别系统。

请从文本中抽取所有命名实体，并按 JSON 格式输出。

实体类别：
{entity_types}

输出格式（必须是合法 JSON 数组）：
[
  {{"entity": "实体文本", "type": "实体类别"}}
]

注意事项：
1. 只抽取文本中明确出现的实体
2. 没有实体时返回空数组 []
3. 不要生成不存在的内容
4. 必须输出合法 JSON

文本：
{text}

请只输出 JSON 数组，不要包含其他内容："""


# ==============================
# Few-shot Prompt
# ==============================

FEW_SHOT_EXAMPLES = [
    {
        "text": "张三在北京大学学习计算机科学",
        "output": '[{"entity": "张三", "type": "name"}, {"entity": "北京大学", "type": "organization"}]',
    },
    {
        "text": "腾讯在深圳发布了新款AI产品",
        "output": '[{"entity": "腾讯", "type": "company"}, {"entity": "深圳", "type": "address"}]',
    },
    {
        "text": "李明在人民日报社担任主编一职",
        "output": '[{"entity": "李明", "type": "name"}, {"entity": "人民日报社", "type": "organization"}, {"entity": "主编", "type": "position"}]',
    },
    {
        "text": "故宫博物院位于北京市中心",
        "output": '[{"entity": "故宫博物院", "type": "organization"}, {"entity": "北京市", "type": "address"}]',
    },
    {
        "text": "华为发布Mate60手机引起广泛关注",
        "output": '[{"entity": "华为", "type": "company"}, {"entity": "Mate60", "type": "game"}]',
    },
]

FEW_SHOT_PROMPT = """你是一个中文命名实体识别系统。

实体类别：
{entity_types}

输出格式（必须是合法 JSON 数组）：
[
  {{"entity": "实体文本", "type": "实体类别"}}
]

以下是几个示例：

{examples}

现在请处理以下文本：

文本：
{text}

请只输出 JSON 数组，不要包含其他内容："""


def build_example_str(examples, k: int = 3) -> str:
    """构建 few-shot 示例文本。"""
    parts = []
    for i, ex in enumerate(examples[:k], 1):
        parts.append(f"示例{i}：\n文本：{ex['text']}\n输出：\n{ex['output']}")
    return "\n\n".join(parts)


def build_zero_shot_prompt(text: str) -> str:
    return ZERO_SHOT_PROMPT.format(
        entity_types=ENTITY_TYPES_DESC.strip(),
        text=text,
    )


def build_few_shot_prompt(text: str, k: int = 3) -> str:
    return FEW_SHOT_PROMPT.format(
        entity_types=ENTITY_TYPES_DESC.strip(),
        examples=build_example_str(FEW_SHOT_EXAMPLES, k),
        text=text,
    )

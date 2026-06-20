"""
生成论文答辩 PPT
=================
用法：pip install python-pptx && python generate_ppt.py
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# ==============================
# 颜色主题
# ==============================
BLUE = RGBColor(0x1a, 0x56, 0xdb)
DARK = RGBColor(0x1e, 0x1e, 0x2e)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY = RGBColor(0x66, 0x66, 0x66)
LGRAY = RGBColor(0xF0, 0xF0, 0xF0)
GREEN = RGBColor(0x2e, 0xcc, 0x71)
RED = RGBColor(0xe7, 0x4c, 0x3c)
ORANGE = RGBColor(0xf3, 0x9c, 0x12)


def add_bg(slide, color=DARK):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title_bar(slide, text, subtitle=None):
    """添加顶部标题栏"""
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()

    txBox = slide.shapes.add_textbox(Inches(0.6), Inches(0.15), Inches(12), Inches(0.7))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(32)
    p.font.color.rgb = WHITE
    p.font.bold = True

    if subtitle:
        txBox2 = slide.shapes.add_textbox(Inches(0.6), Inches(0.7), Inches(12), Inches(0.4))
        tf2 = txBox2.text_frame
        p2 = tf2.paragraphs[0]
        p2.text = subtitle
        p2.font.size = Pt(14)
        p2.font.color.rgb = RGBColor(0xCC, 0xDD, 0xFF)


def add_textbox(slide, left, top, width, height, text, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.alignment = align
    return tf


def add_bullet_list(slide, left, top, width, height, items, size=16, color=DARK, spacing=Pt(6)):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = spacing
        p.level = 0
    return tf


def add_card(slide, left, top, width, height, title, value, sub="", color=BLUE):
    """添加指标卡片"""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    card.line.width = Pt(1)
    card.shadow.inherit = False

    # 顶部色条
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                  Inches(left), Inches(top),
                                  Inches(width), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()

    add_textbox(slide, left + 0.2, top + 0.15, width - 0.4, 0.4, title, 14, GRAY)
    add_textbox(slide, left + 0.2, top + 0.5, width - 0.4, 0.6, value, 28, DARK, bold=True)
    if sub:
        add_textbox(slide, left + 0.2, top + 1.0, width - 0.4, 0.3, sub, 12, GRAY)


def add_table(slide, left, top, width, height, headers, rows):
    """添加表格"""
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers),
                                          Inches(left), Inches(top),
                                          Inches(width), Inches(height))
    table = table_shape.table

    # 表头
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(11)
            p.font.bold = True
            p.font.color.rgb = WHITE
            p.alignment = PP_ALIGN.CENTER
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE

    # 数据行
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(10)
                p.font.color.rgb = DARK
                p.alignment = PP_ALIGN.CENTER
            if i % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = LGRAY

    return table


# ============================================================
# Slide 1: 封面
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
add_bg(slide)

add_textbox(slide, 1, 1.5, 11, 1.2,
            "中文细粒度命名实体识别（NER）对比实验", 40, WHITE, bold=True, align=PP_ALIGN.CENTER)
add_textbox(slide, 1, 2.8, 11, 0.8,
            "小模型全参数微调 vs 大语言模型提示学习 vs LoRA 参数高效微调", 22, RGBColor(0xAA, 0xBB, 0xFF), align=PP_ALIGN.CENTER)

# 分隔线
line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(4.5), Inches(3.8), Inches(4), Inches(0.04))
line.fill.solid(); line.fill.fore_color.rgb = BLUE; line.line.fill.background()

add_textbox(slide, 1, 4.2, 11, 0.5, "CLUENER2020 数据集 · 10 类细粒度实体 · 11 组对比实验", 16, GRAY, align=PP_ALIGN.CENTER)
add_textbox(slide, 1, 5.5, 11, 0.5, "2026-06-18", 14, GRAY, align=PP_ALIGN.CENTER)

# ============================================================
# Slide 2: 目录
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "目录")

items = [
    "1. 研究背景与动机",
    "2. 实验设置 — 数据集、方法、评估指标",
    "3. 实验结果 — 11 组实验完整对比",
    "4. LoRA 深度分析 — 效率与性能的最佳平衡",
    "5. 分析与讨论 — 模型规模、Few-shot、JSON 稳定性",
    "6. 结论与建议",
]
add_bullet_list(slide, 1.5, 1.8, 10, 5, items, 24, WHITE, spacing=Pt(14))

# ============================================================
# Slide 3: 研究背景
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "1. 研究背景与动机")

add_textbox(slide, 0.8, 1.5, 5.5, 0.5, "NER 任务的三种主流范式", 22, BLUE, bold=True)

items1 = [
    "🔵 全参数微调 (Full Fine-tuning)：",
    "   在小模型（RoBERTa）上更新全部参数，性能最优但成本高",
    "",
    "🟢 提示学习 (Prompting)：",
    "   利用大语言模型的 Zero-shot / Few-shot 能力，无需训练",
    "",
    "🟠 参数高效微调 (PEFT)：",
    "   如 LoRA，仅训练 0.06% 参数，在效率和性能间取得平衡",
]
add_bullet_list(slide, 0.8, 2.2, 5.5, 4.5, items1, 15, WHITE, spacing=Pt(2))

add_textbox(slide, 7.5, 1.5, 5, 0.5, "核心研究问题", 22, BLUE, bold=True)

items2 = [
    "❶ 三种范式在中文细粒度 NER 上表现如何？",
    "",
    "❷ LoRA 能否以极少参数接近全参微调效果？",
    "",
    "❸ 模型规模对提示学习性能的影响有多大？",
    "",
    "❹ Few-shot 示例数量的影响规律？",
]
add_bullet_list(slide, 7.5, 2.2, 5, 4.5, items2, 15, WHITE, spacing=Pt(4))

# ============================================================
# Slide 4: 实验设置
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "2. 实验设置", "CLUENER2020 数据集 · 4 类方法 · 6 个模型 · 11 组实验")

add_textbox(slide, 0.8, 1.5, 5.5, 0.4, "数据集：CLUENER2020", 20, BLUE, bold=True)
items1 = [
    "• 10 类细粒度实体（人名、公司、地址等）",
    "• 训练 8,000 / 验证 1,000 / 测试 1,074 条",
    "• 平均长度 ~37 字/条，平均实体 ~2.2 个/条",
    "• 类别分布不均衡：name(2984) >> book(897)",
]
add_bullet_list(slide, 0.8, 2.0, 5.5, 2.5, items1, 14, WHITE)

add_textbox(slide, 7.5, 1.5, 5, 0.4, "实验方法", 20, BLUE, bold=True)

headers = ["方法", "模型", "参数量", "F1"]
rows = [
    ["RoBERTa 全参微调", "chinese-roberta-wwm-ext", "102M", "0.7465"],
    ["LLM + LoRA", "Qwen2.5-3B-Instruct", "1.8M (0.06%)", "0.7361"],
    ["LLM Zero-shot", "gpt-5.5 / Qwen-plus / 0.5B", "API / 3B / 0.5B", "0.08~0.60"],
    ["LLM Few-shot", "gpt-5.5 / Qwen-plus / 0.5B", "API / 3B / 0.5B", "0.09~0.61"],
]
add_table(slide, 7.2, 2.0, 5.5, 2.5, headers, rows)

add_textbox(slide, 0.8, 4.8, 11, 0.4, "LoRA 配置", 20, BLUE, bold=True)
items3 = [
    "• 基座模型：Qwen2.5-3B-Instruct（4-bit QLoRA 量化）",
    "• LoRA 秩 r=8, alpha=16, dropout=0.05, 目标模块: q_proj, v_proj",
    "• 可训练参数：1,843,200 / 3,087,781,888 = 0.0597%",
    "• 训练：3 epochs, batch=2, gradient accumulation=4, lr=2e-4, fp16",
]
add_bullet_list(slide, 0.8, 5.3, 11, 2, items3, 14, WHITE)

# ============================================================
# Slide 5: 实验结果总表
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "3. 实验结果", "11 组实验完整对比 · 按 F1 降序排列")

headers = ["排名", "方法", "模型", "F1", "Precision", "Recall", "JSON%"]
rows = [
    ["🥇", "RoBERTa (全参微调)", "102M", "0.7465", "0.7124", "0.7840", "100%"],
    ["🥈", "LLM + LoRA 🆕", "Qwen2.5-3B", "0.7361", "0.7525", "0.7204", "100%"],
    ["🥉", "gpt-5.5 Few-shot k=3", "API", "0.6137", "0.5837", "0.6471", "97%"],
    ["4", "gpt-5.5 Few-shot k=1", "API", "0.6066", "0.5897", "0.6244", "97%"],
    ["5", "gpt-5.5 Zero-shot", "API", "0.5969", "0.5877", "0.6063", "96%"],
    ["6", "Qwen-plus Few-shot k=1", "API", "0.5127", "0.5236", "0.5023", "94%"],
    ["7", "Qwen-plus Zero-shot", "API", "0.5000", "0.5455", "0.4615", "83%"],
    ["8", "Qwen-plus Few-shot k=3", "API", "0.4826", "0.4952", "0.4706", "90%"],
    ["9", "Qwen0.5B Few-shot k=3", "0.5B", "0.1109", "0.0899", "0.1448", "89%"],
    ["10", "Qwen0.5B Few-shot k=1", "0.5B", "0.0914", "0.0747", "0.1176", "88%"],
    ["11", "Qwen0.5B Zero-shot", "0.5B", "0.0803", "0.0754", "0.0860", "71%"],
]
add_table(slide, 0.5, 1.5, 12.3, 4.5, headers, rows)

add_textbox(slide, 0.8, 6.3, 11, 0.8,
            "💡 LoRA 以仅 0.06% 的可训练参数达到 F1=0.7361，接近 RoBERTa 全参微调（0.7465），远超所有提示学习方法！",
            16, ORANGE, bold=True, align=PP_ALIGN.CENTER)

# ============================================================
# Slide 6: LoRA 深度分析
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "4. LoRA 深度分析", "效率与性能的最佳平衡")

# 指标卡片
add_card(slide, 0.5, 1.5, 2.8, 1.5, "F1 分数", "0.7361", "仅差全参 0.0104", BLUE)
add_card(slide, 3.6, 1.5, 2.8, 1.5, "Precision", "0.7525", "超过 RoBERTa!", GREEN)
add_card(slide, 6.7, 1.5, 2.8, 1.5, "训练参数", "0.06%", "180万 / 30亿", ORANGE)
add_card(slide, 9.8, 1.5, 2.8, 1.5, "模型大小", "~7 MB", "仅 LoRA 适配器", RED)

add_textbox(slide, 0.8, 3.5, 11, 0.4, "LoRA vs RoBERTa 对比", 20, BLUE, bold=True)

headers = ["对比维度", "RoBERTa (全参微调)", "LoRA (Qwen2.5-3B)", "对比"]
rows = [
    ["F1", "0.7465", "0.7361", "-1.4%"],
    ["Precision", "0.7124", "0.7525", "+5.6% 🏆"],
    ["Recall", "0.7840", "0.7204", "-8.1%"],
    ["训练参数量", "102M (100%)", "1.8M (0.06%)", "-99.94% 🏆"],
    ["模型存储", "~400MB", "~7MB (适配器)", "-98.3% 🏆"],
]
add_table(slide, 1.5, 4.0, 10, 2.5, headers, rows)

# ============================================================
# Slide 7: 分析与讨论
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "5. 分析与讨论")

add_textbox(slide, 0.8, 1.5, 5.5, 0.4, "模型规模与 Few-shot 的关系", 18, BLUE, bold=True)

items1 = [
    "• 模型规模决定性能天花板",
    "  gpt-5.5 >> Qwen-plus >> Qwen0.5B",
    "",
    "• Few-shot 对小模型帮助更大（相对提升）",
    "  Qwen0.5B: Zero→k=3 提升 +38%",
    "  gpt-5.5: Zero→k=3 提升 +2.8%",
    "",
    "• 但小模型绝对分数仍极低",
    "  Qwen0.5B k=3: F1=0.11 vs gpt z-shot: 0.60",
]
add_bullet_list(slide, 0.8, 2.0, 5.5, 4.5, items1, 13, WHITE)

add_textbox(slide, 7, 1.5, 5.5, 0.4, "JSON 输出稳定性分析", 18, BLUE, bold=True)

items2 = [
    "• 微调方法（RoBERTa/LoRA）: 100%",
    "  结构化输出天然稳定",
    "",
    "• 大语言模型 (gpt-5.5): 96-97%",
    "  指令理解能力强",
    "",
    "• 小模型 (Qwen0.5B): 71-89%",
    "  格式约束理解不足",
    "",
    "• Few-shot 显著提升格式稳定性",
    "  Qwen0.5B: 71% → 89% (+18%)",
]
add_bullet_list(slide, 7, 2.0, 5.5, 4.5, items2, 13, WHITE)

# ============================================================
# Slide 8: RoBERTa 各类型分析
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "5.2 RoBERTa 各实体类型表现", "不同类型识别难度差异显著")

headers = ["实体类型", "F1", "Precision", "Recall", "难度分析"]
rows = [
    ["🥇 name (人名)", "0.8806", "0.8670", "0.8946", "模式固定，易于识别"],
    ["🥈 game (游戏)", "0.7702", "0.7440", "0.7983", "书名号等明显标记"],
    ["🥉 company (公司)", "0.7661", "0.7114", "0.8299", "常见后缀（有限公司）"],
    ["government (政府)", "0.7583", "0.6759", "0.8636", "召回率高但精度低"],
    ["position (职位)", "0.7568", "0.7500", "0.7638", "较稳定"],
    ["movie (电影)", "0.7344", "0.7344", "0.7344", "《》标记明显"],
    ["organization (组织)", "0.7241", "0.6983", "0.7518", "存在歧义"],
    ["scene (场景)", "0.6541", "0.5789", "0.7516", "边界模糊"],
    ["🔴 address (地址)", "0.5988", "0.5760", "0.6234", "跨度大、变化多"],
]
add_table(slide, 0.5, 1.5, 12.3, 4.5, headers, rows)

add_textbox(slide, 0.8, 6.3, 11, 0.5,
            "💡 地址是最难识别的类型（跨度大），人名最简单（模式固定）。实体类别不均衡加剧了这一差距。",
            14, GRAY, align=PP_ALIGN.CENTER)

# ============================================================
# Slide 9: 结论与建议
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_title_bar(slide, "6. 结论与建议")

add_textbox(slide, 0.8, 1.5, 5.5, 0.4, "核心发现", 22, BLUE, bold=True)

items1 = [
    "❶ 全参微调最优：RoBERTa F1=0.7465",
    "",
    "❷ LoRA 性价比之王：F1=0.7361",
    "   仅训练 0.06% 参数，接近全参效果",
    "",
    "❸ 大模型 Zero-shot：F1=0.5969",
    "   无需训练即可达微调效果 80%",
    "",
    "❹ 模型规模是瓶颈：0.5B 难以胜任",
]
add_bullet_list(slide, 0.8, 2.0, 5.5, 4.5, items1, 16, WHITE, spacing=Pt(3))

add_textbox(slide, 7, 1.5, 5.5, 0.4, "场景推荐方案", 22, BLUE, bold=True)

headers = ["场景", "推荐方法", "预期 F1"]
rows = [
    ["充足数据 + GPU", "RoBERTa 全参微调", "~0.75"],
    ["有限 GPU 🏆", "LoRA + Qwen2.5-3B", "~0.74"],
    ["少量标注数据", "Few-shot + gpt-5.5", "~0.61"],
    ["零标注数据", "Zero-shot + gpt-5.5", "~0.60"],
    ["实时/离线推理", "RoBERTa 微调", "~0.75"],
]
add_table(slide, 7, 2.0, 5.5, 2.5, headers, rows)

add_textbox(slide, 7, 5.0, 5.5, 1.5,
            "🏆 LoRA 是资源受限场景下的最优选择\n"
            "• 训练 20 分钟即可达到接近全参微调的效果\n"
            "• 适配器仅 7MB，易于部署和分发\n"
            "• 可在消费级 GPU 上运行",
            14, WHITE)

# ============================================================
# Slide 10: 致谢
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)

add_textbox(slide, 1, 2, 11, 1, "谢谢！", 60, WHITE, bold=True, align=PP_ALIGN.CENTER)
add_textbox(slide, 1, 3.2, 11, 0.8, "感谢聆听 · 欢迎提问", 28, RGBColor(0xAA, 0xBB, 0xFF), align=PP_ALIGN.CENTER)

line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(4.5), Inches(4.2), Inches(4), Inches(0.04))
line.fill.solid(); line.fill.fore_color.rgb = BLUE; line.line.fill.background()

add_textbox(slide, 1, 4.8, 11, 0.5, "CLUENER2020 · RoBERTa · GPT-5.5 · Qwen2.5 · LoRA", 16, GRAY, align=PP_ALIGN.CENTER)
add_textbox(slide, 1, 5.5, 11, 0.5, "代码：https://github.com/your-repo/ner-llm-experiment", 14, GRAY, align=PP_ALIGN.CENTER)

# ==============================
# 保存
# ==============================
output_path = "report_figures/NER_对比实验汇报.pptx"
prs.save(output_path)
print(f"✅ PPT 已生成: {output_path}")

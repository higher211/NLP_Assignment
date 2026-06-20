from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "ppt_report"
FIG_DIR = ROOT / "report_figures"
OUT = OUT_DIR / "NER_系统工程汇报.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

BLUE = RGBColor(0x1A, 0x56, 0xDB)
CYAN = RGBColor(0x22, 0xC7, 0xFF)
DARK = RGBColor(0x0B, 0x14, 0x24)
PANEL = RGBColor(0x12, 0x24, 0x3A)
PANEL2 = RGBColor(0x0F, 0x1B, 0x2D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0xB9, 0xC7, 0xD8)
GREEN = RGBColor(0x7E, 0xD9, 0x5A)
ORANGE = RGBColor(0xF5, 0x9E, 0x2C)
RED = RGBColor(0xEF, 0x5B, 0x5B)


def slide_blank():
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = DARK
    return slide


def rect(slide, x, y, w, h, color, line=None, radius=False):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    return shape


def textbox(slide, x, y, w, h, text, size=18, color=WHITE, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = "Microsoft YaHei"
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.alignment = align
    return box


def title_bar(slide, title, subtitle=None):
    rect(slide, 0, 0, 13.333, 0.95, BLUE)
    textbox(slide, 0.55, 0.08, 12.2, 0.48, title, 28, WHITE, True)
    if subtitle:
        textbox(slide, 0.58, 0.56, 12, 0.25, subtitle, 12, RGBColor(0xD6, 0xE7, 0xFF))


def bullet_list(slide, x, y, w, h, items, size=15, color=WHITE, gap=4):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.font.name = "Microsoft YaHei"
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(gap)
    return box


def card(slide, x, y, w, h, title, value, note="", accent=BLUE):
    rect(slide, x, y, w, h, PANEL, RGBColor(0x2B, 0x5A, 0x88), True)
    rect(slide, x, y, w, 0.06, accent)
    textbox(slide, x + 0.18, y + 0.12, w - 0.36, 0.25, title, 12, MUTED)
    textbox(slide, x + 0.18, y + 0.42, w - 0.36, 0.42, value, 24, WHITE, True)
    if note:
        textbox(slide, x + 0.18, y + 0.9, w - 0.36, 0.28, note, 10, MUTED)


def picture(slide, path, x, y, w, h):
    path = str(path)
    holder = rect(slide, x, y, w, h, RGBColor(0xF8, 0xFA, 0xFC), RGBColor(0xB8, 0xC7, 0xD9), True)
    holder.fill.transparency = 0
    slide.shapes.add_picture(path, Inches(x + 0.08), Inches(y + 0.08), width=Inches(w - 0.16), height=Inches(h - 0.16))


def table(slide, x, y, w, h, headers, rows, font_size=10):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    for j, head in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = head
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        for p in cell.text_frame.paragraphs:
            p.font.name = "Microsoft YaHei"
            p.font.size = Pt(font_size)
            p.font.bold = True
            p.font.color.rgb = WHITE
            p.alignment = PP_ALIGN.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xE9, 0xF0, 0xF8) if i % 2 == 0 else RGBColor(0xF8, 0xFB, 0xFF)
            for p in cell.text_frame.paragraphs:
                p.font.name = "Microsoft YaHei"
                p.font.size = Pt(font_size)
                p.font.color.rgb = RGBColor(0x16, 0x24, 0x33)
                p.alignment = PP_ALIGN.CENTER
    return tbl


# Slide 1
s = slide_blank()
textbox(s, 0.75, 1.35, 12, 0.9, "中文细粒度命名实体识别对比实验", 40, WHITE, True, PP_ALIGN.CENTER)
textbox(s, 1.1, 2.35, 11.2, 0.45, "RoBERTa 全参数微调 · LLM Prompting · LoRA 参数高效微调", 20, RGBColor(0xC6, 0xDD, 0xFF), False, PP_ALIGN.CENTER)
rect(s, 4.35, 3.05, 4.6, 0.05, CYAN)
textbox(s, 1.2, 3.45, 10.9, 0.4, "CLUENER2020 · 10 类实体 · 11 组对比实验", 17, MUTED, False, PP_ALIGN.CENTER)
for i, (t, v, c) in enumerate([("最佳 F1", "0.7465", GREEN), ("LoRA 参数", "0.0597%", ORANGE), ("JSON 稳定", "100%", CYAN)]):
    card(s, 2.1 + i * 3.05, 4.55, 2.55, 1.25, t, v, "", c)
textbox(s, 1, 6.45, 11.2, 0.35, "系统工程 · 实验结果 · 错误分析 · 场景建议", 14, MUTED, False, PP_ALIGN.CENTER)

# Slide 2
s = slide_blank()
title_bar(s, "项目工程与系统目标", "从数据到模型、评估、图表和报告的完整实验闭环")
rect(s, 0.65, 1.35, 5.0, 5.55, PANEL, RGBColor(0x28, 0x65, 0x9E), True)
textbox(s, 0.95, 1.55, 4.4, 0.35, "工程结构", 20, CYAN, True)
bullet_list(s, 0.95, 2.05, 4.4, 4.3, [
    "data/：原始与 BIO / 指令格式数据",
    "roberta_baseline/：全参数微调基线",
    "llm_prompting/：Zero-shot / Few-shot",
    "llm_lora/：Qwen2.5 LoRA 微调",
    "utils/：格式转换、F1、JSON 解析",
    "results/ 与 report_figures/：结果与图表"
], 14, WHITE, 7)
for i, (t, n, c) in enumerate([
    ("数据转换", "CLUENER → BIO / Instruction", CYAN),
    ("模型实验", "RoBERTa / Prompting / LoRA", GREEN),
    ("统一评估", "实体级 F1 + JSON 成功率", ORANGE),
    ("报告生成", "图表、论文、PPT", BLUE),
]):
    card(s, 6.2, 1.35 + i * 1.38, 6.35, 1.05, t, n, "", c)

# Slide 3
s = slide_blank()
title_bar(s, "实验设计与数据集", "CLUENER2020 中文细粒度 NER benchmark")
card(s, 0.7, 1.35, 2.5, 1.25, "训练集", "8,000", "条样本", BLUE)
card(s, 3.45, 1.35, 2.5, 1.25, "验证集", "1,000", "条样本", CYAN)
card(s, 6.2, 1.35, 2.5, 1.25, "测试集", "1,074", "条样本", GREEN)
card(s, 8.95, 1.35, 3.45, 1.25, "实体类别", "10 类", "name / company / address / ...", ORANGE)
textbox(s, 0.85, 3.0, 5.4, 0.35, "评估指标", 20, CYAN, True)
bullet_list(s, 0.85, 3.5, 5.4, 2.6, [
    "实体级 Precision / Recall / F1",
    "精确匹配实体文本和实体类型",
    "LLM 输出合法 JSON 的比例",
    "推理耗时与可部署性"
], 16, WHITE, 9)
textbox(s, 7.0, 3.0, 5.2, 0.35, "实验矩阵", 20, CYAN, True)
table(s, 7.0, 3.5, 5.4, 2.6, ["范式", "模型", "组数"], [
    ["全参微调", "RoBERTa-wwm-ext", "1"],
    ["Prompting", "GPT-5.5 / Qwen-plus / Qwen0.5B", "9"],
    ["LoRA", "Qwen2.5-3B-Instruct", "1"],
], 9)

# Slide 4
s = slide_blank()
title_bar(s, "三类方法与实现路径", "样张风格延续：三列方法卡 + 底部统一评估管线")
for i, (head, bullets, accent) in enumerate([
    ("RoBERTa 全参微调", ["BIO 标签序列", "TokenClassification", "102M 参数", "F1=0.7465"], GREEN),
    ("LLM Prompting", ["Zero-shot / Few-shot", "严格 JSON 输出", "GPT-5.5 / Qwen-plus / 0.5B", "无需训练"], CYAN),
    ("LoRA 微调", ["Qwen2.5-3B-Instruct", "r=8, alpha=16", "仅训练 0.0597% 参数", "F1=0.7361"], ORANGE),
]):
    x = 0.65 + i * 4.23
    rect(s, x, 1.45, 3.8, 4.25, PANEL, RGBColor(0x28, 0x65, 0x9E), True)
    textbox(s, x + 0.25, 1.75, 3.3, 0.42, head, 21, WHITE, True, PP_ALIGN.CENTER)
    rect(s, x + 0.3, 2.35, 3.2, 0.04, accent)
    bullet_list(s, x + 0.45, 2.75, 3.1, 2.35, bullets, 16, WHITE, 10)
rect(s, 0.8, 6.08, 11.7, 0.65, PANEL2, RGBColor(0x25, 0x82, 0xBA), True)
textbox(s, 0.95, 6.2, 11.4, 0.35, "数据转换  →  模型训练/推理  →  JSON/BIO 解析  →  实体级 F1 评估", 18, WHITE, True, PP_ALIGN.CENTER)

# Slide 5
s = slide_blank()
title_bar(s, "总体结果对比", "11 组实验完整对比：微调方法形成第一梯队")
picture(s, FIG_DIR / "fig1_f1_comparison.png", 0.55, 1.25, 8.3, 5.65)
card(s, 9.15, 1.35, 3.45, 1.25, "RoBERTa 最高", "F1=0.7465", "结构化 NER 最强基线", GREEN)
card(s, 9.15, 2.95, 3.45, 1.25, "LoRA 接近最优", "F1=0.7361", "仅低 0.0104", ORANGE)
card(s, 9.15, 4.55, 3.45, 1.25, "Prompting 最优", "0.6137", "GPT-5.5 Few-shot k=3", CYAN)

# Slide 6
s = slide_blank()
title_bar(s, "多指标对比：Precision / Recall / F1", "RoBERTa 召回领先，LoRA 精确率更高")
picture(s, FIG_DIR / "fig2_prf_comparison.png", 0.55, 1.25, 8.3, 5.65)
bullet_list(s, 9.2, 1.55, 3.35, 4.8, [
    "RoBERTa Recall=0.7840，覆盖更多真实实体",
    "LoRA Precision=0.7525，误报控制更强",
    "微调体系明显领先所有 Prompting 方法",
    "GPT-5.5 无需训练，可作为快速原型方案"
], 15, WHITE, 14)

# Slide 7
s = slide_blank()
title_bar(s, "LoRA 深度分析", "效率与性能的最佳平衡")
for i, (t, v, n, c) in enumerate([
    ("F1", "0.7361", "接近 RoBERTa", GREEN),
    ("Precision", "0.7525", "超过 RoBERTa", CYAN),
    ("训练参数", "0.0597%", "180 万 / 30 亿", ORANGE),
    ("适配器", "~7 MB", "易部署迁移", BLUE),
]):
    card(s, 0.7 + i * 3.1, 1.25, 2.7, 1.15, t, v, n, c)
picture(s, FIG_DIR / "fig6_lora_vs_roberta_radar.png", 0.85, 2.75, 6.2, 4.2)
table(s, 7.35, 2.85, 5.2, 3.7, ["维度", "RoBERTa", "LoRA"], [
    ["F1", "0.7465", "0.7361"],
    ["Precision", "0.7124", "0.7525"],
    ["训练参数", "102M", "1.8M"],
    ["保存成本", "全量模型", "小适配器"],
], 10)

# Slide 8
s = slide_blank()
title_bar(s, "实体类型差异与错误来源", "实体类型难度不均衡，地址与场景类边界最难")
picture(s, FIG_DIR / "fig3_entity_analysis.png", 0.55, 1.25, 8.0, 5.65)
card(s, 8.9, 1.35, 3.6, 1.05, "最容易", "name F1=0.8806", "人名模式相对固定", GREEN)
card(s, 8.9, 2.7, 3.6, 1.05, "最困难", "address F1=0.5988", "跨度大、边界变化多", RED)
bullet_list(s, 9.05, 4.15, 3.25, 1.95, [
    "边界错误：实体跨度偏短或偏长",
    "类型混淆：实体对但类别错",
    "幻觉：预测不存在实体",
    "JSON 错误：输出格式不合法"
], 12, WHITE, 5)

# Slide 9
s = slide_blank()
title_bar(s, "Prompting 分析：Few-shot 与格式稳定性", "示例能提升表现，但模型规模决定上限")
picture(s, FIG_DIR / "fig4_fewshot_impact.png", 0.55, 1.25, 6.2, 5.65)
picture(s, FIG_DIR / "fig5_json_success.png", 6.95, 1.25, 5.75, 3.35)
bullet_list(s, 7.15, 4.85, 5.25, 1.55, [
    "GPT-5.5：0.5969 → 0.6137",
    "Qwen0.5B 相对提升明显，但绝对 F1 仍低",
    "微调方法 JSON 成功率 100%"
], 14, WHITE, 6)

# Slide 10
s = slide_blank()
title_bar(s, "结论与推荐方案", "根据数据、资源与部署目标选择方法")
for i, (t, v, n, c) in enumerate([
    ("充足标注数据", "RoBERTa 全参微调", "结构化 NER 最强基线，F1 约 0.75", GREEN),
    ("有限 GPU", "LoRA + Qwen2.5-3B", "性能接近全参，训练参数极少", ORANGE),
    ("少/零样本", "GPT-5.5 Prompting", "无需训练，适合快速原型", CYAN),
]):
    card(s, 0.8 + i * 4.1, 1.45, 3.55, 1.55, t, v, n, c)
table(s, 1.25, 3.65, 10.8, 2.2, ["场景", "推荐方法", "预期 F1", "理由"], [
    ["有标注数据 + GPU", "RoBERTa", "~0.75", "稳定、召回强"],
    ["资源受限 + 有标注", "LoRA", "~0.74", "参数少、易迁移"],
    ["快速验证 / 零训练", "GPT-5.5 Prompting", "~0.60", "部署快、成本低"],
], 11)
textbox(s, 1.0, 6.35, 11.3, 0.45, "核心结论：小模型微调仍强，LoRA 是最佳折中，Prompting 适合快速原型。", 20, WHITE, True, PP_ALIGN.CENTER)


OUT_DIR.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(OUT)

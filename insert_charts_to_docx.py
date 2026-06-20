"""
将生成的图表插入到 Nature 风格论文 DOCX 中
============================================
"""

from docx import Document
from docx.shared import Inches, Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
import os

DOC_PATH = 'report_figures/NER_系统性对比论文_Nature风格.docx'
IMG_DIR = 'report_figures'

# 读取已有文档
doc = Document(DOC_PATH)

# 图标题样式
def add_figure_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    run.italic = True
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    return p


def insert_image_after_paragraph(doc, para_index, img_path, width=Inches(5.5)):
    """在指定段落之后插入图片。"""
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(img_path, width=width)
    # 移动图片段落到目标段落之后
    para_element = doc.paragraphs[para_index]._element
    img_element = img_para._element
    para_element.addnext(img_element)
    return para_index + 1  # 返回插入位置


# ==============================
# 查找各章节的关键段落并插入图片
# ==============================

# 获取所有段落
paras = doc.paragraphs
print(f'文档共 {len(paras)} 段')

# 图1: F1 对比 → 插入到"3.2 总体对比"的表格之后
# 搜索表格之后的段落文本
for i, p in enumerate(paras):
    if '表 2 展示了全部 11 组实验' in p.text:
        insert_after_para = i
        break

if insert_after_para:
    p = paras[insert_after_para]
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(os.path.join(IMG_DIR, 'fig1_f1_comparison.png'), width=Inches(5.8))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run('图 1：全部 11 组实验 F1 分数对比。颜色表示方法类别，虚线划分四个性能梯队。')
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    para_elem = p._element
    img_elem = img_para._element
    cap_elem = cap._element
    para_elem.addnext(img_elem)
    img_elem.addnext(cap_elem)
    print(f'✅ 图1 已插入到第 {insert_after_para} 段后')

# 图2: PRF 对比 → 插入到图1后面的分析段落后
for i, p in enumerate(paras):
    if '实验结果呈现出清晰的四个梯队' in p.text:
        insert_after_para = i
        break

if insert_after_para:
    p = paras[insert_after_para]
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(os.path.join(IMG_DIR, 'fig2_prf_comparison.png'), width=Inches(5.5))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run('图 2：Top 5 方法的 Precision / Recall / F1 分组对比。')
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    para_elem = p._element
    img_elem = img_para._element
    cap_elem = cap._element
    para_elem.addnext(img_elem)
    img_elem.addnext(cap_elem)
    print(f'✅ 图2 已插入到第 {insert_after_para} 段后')

# 图3: 实体类型分析 → 插入到"3.3 各实体类型分析"文字后
target_table3 = doc.tables[3]  # 实体类型表
for i, p in enumerate(paras):
    if '人名（name）是最易识别的类型' in p.text:
        insert_after_para = i
        break

if insert_after_para:
    p = paras[insert_after_para]
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(os.path.join(IMG_DIR, 'fig3_entity_analysis.png'), width=Inches(5.5))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run('图 2：RoBERTa 全参数微调在各实体类型上的 F1/Precision/Recall。绿色=容易，黄色=中等，红色=困难。')
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    para_elem = p._element
    img_elem = img_para._element
    cap_elem = cap._element
    para_elem.addnext(img_elem)
    img_elem.addnext(cap_elem)
    print(f'✅ 图3 已插入到第 {insert_after_para} 段后')

# 图4: Few-shot 影响 → 插入到"3.4 消融实验"后
for i, p in enumerate(paras):
    if '上述结果表明：大语言模型从少样本中获益较小' in p.text:
        insert_after_para = i
        break

if insert_after_para:
    p = paras[insert_after_para]
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(os.path.join(IMG_DIR, 'fig4_fewshot_impact.png'), width=Inches(4.8))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run('图 3：示例数量（k=0,1,3）对三个模型 Few-shot F1 的影响。箭头标注从 k=0 到 k=3 的相对提升幅度。')
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    para_elem = p._element
    img_elem = img_para._element
    cap_elem = cap._element
    para_elem.addnext(img_elem)
    img_elem.addnext(cap_elem)
    print(f'✅ 图4 已插入到第 {insert_after_para} 段后')

# 图5: JSON 成功率 → 插入到"3.5 JSON 输出格式稳定性"最后
for i, p in enumerate(paras):
    if '少样本对 Qwen0.5B 格式稳定性的提升最为明显' in p.text:
        insert_after_para = i
        break

if insert_after_para:
    p = paras[insert_after_para]
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(os.path.join(IMG_DIR, 'fig5_json_success.png'), width=Inches(5.2))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run('图 4：各方法的 JSON 格式输出成功率对比。微调方法（RoBERTa、LoRA）天然为 100%。')
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    para_elem = p._element
    img_elem = img_para._element
    cap_elem = cap._element
    para_elem.addnext(img_elem)
    img_elem.addnext(cap_elem)
    print(f'✅ 图5 已插入到第 {insert_after_para} 段后')

# 图6: LoRA vs RoBERTa 雷达图 → 插入到"4.1 LoRA"讨论后
for i, p in enumerate(paras):
    if '从实用角度看，LoRA 的优势体现在三个方面' in p.text:
        insert_after_para = i
        break

if insert_after_para:
    p = paras[insert_after_para]
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(os.path.join(IMG_DIR, 'fig6_lora_vs_roberta_radar.png'), width=Inches(4.5))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run('图 5：LoRA 与 RoBERTa 五项维度雷达图对比（F1、Precision、Recall、存储效率、训练效率）。')
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    para_elem = p._element
    img_elem = img_para._element
    cap_elem = cap._element
    para_elem.addnext(img_elem)
    img_elem.addnext(cap_elem)
    print(f'✅ 图6 已插入到第 {insert_after_para} 段后')

# 图7: 模型规模-性能 → 插入到"4.2 模型规模"后
for i, p in enumerate(paras):
    if '这说明，对于结构化 NLP 任务' in p.text:
        insert_after_para = i
        break

if insert_after_para:
    p = paras[insert_after_para]
    img_para = doc.add_paragraph()
    img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = img_para.add_run()
    run.add_picture(os.path.join(IMG_DIR, 'fig7_scale_vs_performance.png'), width=Inches(5.0))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run('图 6：模型参数量（对数尺度）与 F1 分数的关系。绿色区域为微调方法，蓝色区域为 API 提示学习方法。')
    r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    para_elem = p._element
    img_elem = img_para._element
    cap_elem = cap._element
    para_elem.addnext(img_elem)
    img_elem.addnext(cap_elem)
    print(f'✅ 图7 已插入到第 {insert_after_para} 段后')

# ==============================
# 保存
# ==============================
output_path = 'report_figures/NER_系统性对比论文_Nature风格_含图.docx'
doc.save(output_path)
print(f'\n✅ 含图论文已保存: {output_path}')

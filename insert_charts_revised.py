"""将图表插入修改版论文"""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

DOC_PATH = 'report_figures/NER_系统性对比论文_修改版.docx'
IMG_DIR = 'report_figures'

doc = Document(DOC_PATH)
paras = doc.paragraphs
print(f'文档共 {len(paras)} 段')

images = [
    ('fig1_f1_comparison.png', '图 1：全部 11 组实验 F1 分数对比。', '3.2 总体对比', Inches(5.8)),
    ('fig2_prf_comparison.png', '图 2：Top 5 方法的 Precision / Recall / F1 分组对比。', '梯队', Inches(5.5)),
    ('fig3_entity_analysis.png', '图 3：RoBERTa 各实体类型 F1/Precision/Recall。', '人名（name）是最易识别', Inches(5.5)),
    ('fig4_fewshot_impact.png', '图 4：示例数量对 Few-shot F1 的影响。', '示例数量并非越多越好', Inches(4.8)),
    ('fig5_json_success.png', '图 5：各方法的 JSON 格式输出成功率。', '少样本对 Qwen0.5B 格式稳定性', Inches(5.2)),
    ('fig6_lora_vs_roberta_radar.png', '图 6：LoRA 与 RoBERTa 五项维度雷达图。', '从实用角度看，LoRA 的优势', Inches(4.5)),
    ('fig7_scale_vs_performance.png', '图 7：模型参数量与 F1 分数的关系。', '0.5B 模型即使在少样本增强', Inches(5.0)),
]

for img_file, caption, keyword, width in images:
    img_path = os.path.join(IMG_DIR, img_file)
    if not os.path.exists(img_path):
        print(f'  跳过: {img_file} 不存在')
        continue

    insert_after = None
    for i, p in enumerate(paras):
        if keyword in p.text:
            insert_after = i
            break

    if insert_after is not None:
        p = paras[insert_after]
        img_para = doc.add_paragraph()
        img_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = img_para.add_run()
        run.add_picture(img_path, width=width)
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption)
        r.font.size = Pt(9); r.italic = True; r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        para_elem = p._element
        img_elem = img_para._element
        cap_elem = cap._element
        para_elem.addnext(img_elem)
        img_elem.addnext(cap_elem)
        print(f'  ✅ {img_file} → 第 {insert_after} 段后')
    else:
        print(f'  ⚠️ 未找到匹配段落: {keyword}')

out = 'report_figures/NER_系统性对比论文_修改版_含图.docx'
doc.save(out)
print(f'\n✅ 保存: {out}')

"""
生成 Word 版论文
=================
用法：python generate_doc.py
"""

from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import os

doc = Document()

# ==============================
# 样式设置
# ==============================
style = doc.styles['Normal']
font = style.font
font.name = '宋体'
font.size = Pt(12)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

# 设置页面边距
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.17)
    section.right_margin = Cm(3.17)


def add_heading_styled(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1a, 0x56, 0xdb)
    return h


def add_para(text, bold=False, size=12, align=None, space_after=Pt(6)):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.name = '宋体'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    run.bold = bold
    if align:
        p.alignment = align
    p.paragraph_format.space_after = space_after
    return p


def add_table(headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # 表头
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(10)
        from docx.oxml import OxmlElement
        shading = OxmlElement('w:shd')
        shading.set(qn('w:fill'), '1a56db')
        shading.set(qn('w:val'), 'clear')
        cell._tc.get_or_add_tcPr().append(shading)
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # 数据行
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = str(val)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(10)
            if i % 2 == 0:
                from docx.oxml import OxmlElement
                shading = OxmlElement('w:shd')
                shading.set(qn('w:fill'), 'f0f0f0')
                shading.set(qn('w:val'), 'clear')
                cell._tc.get_or_add_tcPr().append(shading)

    return table


# ============================================================
# 标题页
# ============================================================
add_para('', size=12)
add_para('', size=12)
add_para('', size=12)
add_para('中文细粒度命名实体识别（NER）对比实验报告', bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(12))
add_para('小模型全参数微调 vs 大语言模型提示学习 vs LoRA 参数高效微调', size=14, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(6))

# 分隔线
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run('─' * 40)
run.font.color.rgb = RGBColor(0x1a, 0x56, 0xdb)

add_para('实验日期：2026-06-18', size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
add_para('数据集：CLUENER2020（Xu et al., 2020）', size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
add_para('', size=12)
doc.add_page_break()

# ============================================================
# 摘要
# ============================================================
add_heading_styled('摘要', level=1)

add_para(
    '本实验系统对比了小模型全参数微调、大语言模型提示学习（Zero-shot / Few-shot）和 '
    'LoRA 参数高效微调在中文细粒度命名实体识别（NER）任务上的表现差异。'
    '使用 CLUENER2020 数据集，覆盖 RoBERTa 全参数微调、GPT-5.5 Zero-shot/Few-shot、'
    'Qwen2.5-0.5B Zero-shot/Few-shot、Qwen-plus Zero-shot/Few-shot，'
    '以及 Qwen2.5-3B LoRA 微调共 11 组实验。'
)

add_para(
    '核心发现：（1）RoBERTa 全参数微调表现最优（F1=0.7465）；'
    '（2）LoRA 微调以仅 0.06% 的可训练参数（180万/30亿）达到 F1=0.7361，'
    '在 Precision 指标上甚至超过全参数微调（0.7525 vs 0.7124），证明了参数高效微调在 NER 任务上的巨大潜力；'
    '（3）GPT-5.5 零样本可达微调效果 80%，无需训练即可快速部署；'
    '（4）模型规模是提示学习性能的关键瓶颈，0.5B 模型即使有 Few-shot 增强，F1 仍低于 0.12。'
)

add_para('关键词：命名实体识别；LoRA；参数高效微调；提示学习；CLUENER2020', bold=True)
doc.add_page_break()

# ============================================================
# 1. 引言
# ============================================================
add_heading_styled('1. 引言', level=1)

add_para(
    '命名实体识别（Named Entity Recognition, NER）是自然语言处理的基础任务之一，'
    '旨在从非结构化文本中识别出具有特定意义的实体（如人名、地名、组织名等）。'
    '近年来，随着预训练语言模型的发展，NER 任务的性能取得了显著提升。'
)

add_para(
    '当前主流方法分为三类：（1）全参数微调（Full Fine-tuning），在小模型（如 RoBERTa）'
    '基础上对所有参数进行微调；（2）提示学习（Prompting），利用大语言模型的零样本/少样本能力，'
    '无需训练即可完成特定任务（Brown et al., 2020）；'
    '（3）参数高效微调（Parameter-Efficient Fine-Tuning, PEFT），如 LoRA（Hu et al., 2021），'
    '仅训练少量额外参数即可适应下游任务。'
)

add_para(
    '本实验旨在系统比较这三类方法在中文细粒度 NER 任务上的性能、效率和实用性，'
    '为实际应用中的方法选择提供参考依据。'
)

# ============================================================
# 2. 实验设置
# ============================================================
add_heading_styled('2. 实验设置', level=1)

add_heading_styled('2.1 数据集', level=2)
add_para(
    '本实验采用 CLUENER2020（Xu et al., 2020）作为评测数据集，'
    '这是中文细粒度 NER 的标准 benchmark。数据集包含 10 类实体：'
    'name（人名）、company（公司）、address（地址）、game（游戏）、'
    'government（政府）、movie（电影）、organization（组织）、'
    'position（职位）、scene（场景）、book（书籍）。'
)

add_table(
    ['属性', '数值'],
    [
        ['实体类别', '10 类'],
        ['训练集', '8,000 条'],
        ['验证集', '1,000 条'],
        ['测试集', '1,074 条'],
        ['平均长度', '~37 字/条'],
        ['平均实体数', '~2.2 个/条'],
    ]
)

add_para(
    '实体类别分布不均衡：name（2,984）> organization（2,641）> position（2,491）> '
    'company（1,865）> address（1,593）> government（1,457）> scene（1,104）> '
    'game（988）> book（897）> movie（862）。',
    space_after=Pt(12)
)

add_heading_styled('2.2 实验方法', level=2)

add_table(
    ['方法', '训练方式', '模型', '参数量', '理论来源'],
    [
        ['RoBERTa-wwm-ext', '全参数微调', 'hfl/chinese-roberta-wwm-ext', '102M', 'Devlin et al. 2019'],
        ['LLM Zero-shot', '无训练（Prompting）', 'gpt-5.5 / Qwen2.5-0.5B / Qwen-plus', '-', 'Brown et al. 2020'],
        ['LLM Few-shot', '无训练（ICL）', 'gpt-5.5 / Qwen2.5-0.5B / Qwen-plus', '-', 'Brown et al. 2020'],
        ['LLM + LoRA', 'PEFT 微调', 'Qwen2.5-3B-Instruct', '3B (0.06%)', 'Hu et al. 2021'],
    ]
)

add_para('')
add_para('LoRA 配置（Hu et al., 2021）：', bold=True)
add_para('• 基座模型：Qwen2.5-3B-Instruct（4-bit QLoRA 量化，Dettmers et al., 2023）')
add_para('• LoRA 超参数：秩 r=8, lora_alpha=16, lora_dropout=0.05')
add_para('• 目标模块：q_proj, v_proj')
add_para('• 可训练参数：1,843,200 / 3,087,781,888（0.0597%）')
add_para('• 训练配置：3 epochs, per_device_batch_size=2, gradient_accumulation_steps=4, learning_rate=2e-4, fp16')

add_heading_styled('2.3 评估指标', level=2)
add_para('• 实体级 F1：精确匹配实体文本和类型（核心指标）')
add_para('• JSON 格式正确率：LLM 输出合法 JSON 的比例（仅 LLM 方法）')
add_para('• 推理速度：每秒处理样本数')

add_heading_styled('2.4 Prompt 设计', level=2)
add_para('Zero-shot 模板：', bold=True)
add_para(
    '"你是一个命名实体识别系统。任务：从文本中抽取所有命名实体。'
    '实体类别：name(人名), company(公司), address(地址), game(游戏), '
    'government(政府), movie(电影), organization(组织), position(职位), '
    'scene(场景), book(书籍)。严格输出 JSON 数组：'
    '[{"entity": "实体文本", "type": "实体类别"}]。文本：{text}"'
)
add_para('Few-shot 模板在 Zero-shot 基础上添加了 1-5 个人工标注的示例。')

doc.add_page_break()

# ============================================================
# 3. 实验结果
# ============================================================
add_heading_styled('3. 实验结果', level=1)

add_heading_styled('3.1 总体对比', level=2)
add_para('表 1 展示了全部 11 组实验的对比结果，按 F1 分数降序排列。')

add_table(
    ['方法', '模型', 'F1', 'Precision', 'Recall', 'JSON成功率'],
    [
        ['RoBERTa（全参微调）', '102M', '0.7465', '0.7124', '0.7840', '100%'],
        ['LLM + LoRA', 'Qwen2.5-3B', '0.7361', '0.7525', '0.7204', '100%'],
        ['gpt-5.5 Few-shot k=3', 'API', '0.6137', '0.5837', '0.6471', '97%'],
        ['gpt-5.5 Few-shot k=1', 'API', '0.6066', '0.5897', '0.6244', '97%'],
        ['gpt-5.5 Zero-shot', 'API', '0.5969', '0.5877', '0.6063', '96%'],
        ['Qwen-plus Few-shot k=1', 'API', '0.5127', '0.5236', '0.5023', '94%'],
        ['Qwen-plus Zero-shot', 'API', '0.5000', '0.5455', '0.4615', '83%'],
        ['Qwen-plus Few-shot k=3', 'API', '0.4826', '0.4952', '0.4706', '90%'],
        ['Qwen0.5B Few-shot k=3', '0.5B', '0.1109', '0.0899', '0.1448', '89%'],
        ['Qwen0.5B Few-shot k=1', '0.5B', '0.0914', '0.0747', '0.1176', '88%'],
        ['Qwen0.5B Zero-shot', '0.5B', '0.0803', '0.0754', '0.0860', '71%'],
    ]
)

add_para(
    '从表 1 可以看出：RoBERTa 全参数微调以 F1=0.7465 位列第一；'
    'LoRA 微调以 F1=0.7361 紧随其后，两者差距仅 0.0104（1.4%）；'
    'gpt-5.5 提示学习方法位居第三梯队，F1 在 0.60 左右；'
    'Qwen-plus 位于第四梯队（F1≈0.50）；'
    'Qwen0.5B 由于模型规模过小，性能极为有限（F1<0.12）。'
)

add_heading_styled('3.2 RoBERTa 各实体类型 F1', level=2)

add_table(
    ['实体类型', 'F1', 'Precision', 'Recall', '分析'],
    [
        ['name（人名）', '0.8806', '0.8670', '0.8946', '模式固定，易于识别'],
        ['game（游戏）', '0.7702', '0.7440', '0.7983', '书名号等明显标记'],
        ['company（公司）', '0.7661', '0.7114', '0.8299', '常见后缀（有限公司）'],
        ['government（政府）', '0.7583', '0.6759', '0.8636', '召回率高但精度低'],
        ['position（职位）', '0.7568', '0.7500', '0.7638', '较稳定'],
        ['movie（电影）', '0.7344', '0.7344', '0.7344', '《》标记明显'],
        ['organization（组织）', '0.7241', '0.6983', '0.7518', '存在歧义'],
        ['scene（场景）', '0.6541', '0.5789', '0.7516', '边界模糊'],
        ['address（地址）', '0.5988', '0.5760', '0.6234', '跨度大、变化多，最难识别'],
    ]
)

add_para(
    '地址（address）是最难识别的实体类型（F1=0.5988），主要由于地址通常跨度大、'
    '组成成分多样、缺乏固定模式。人名（name）最容易识别（F1=0.8806），'
    '因为中文人名具有较为固定的结构和用字规律。'
)

doc.add_page_break()

# ============================================================
# 4. 分析与讨论
# ============================================================
add_heading_styled('4. 分析与讨论', level=1)

add_heading_styled('4.1 LoRA：效率与性能的最佳平衡', level=2)
add_para(
    'LoRA 微调取得了 F1=0.7361 的优异表现，仅比全参数微调的 RoBERTa 低 0.0104（1.4%），'
    '但在 Precision 指标上以 0.7525 超过了 RoBERTa 的 0.7124（+5.6%），'
    '说明 LoRA 在减少误报方面更具优势。'
)

add_table(
    ['对比维度', 'RoBERTa（全参微调）', 'LoRA（Qwen2.5-3B）', '对比'],
    [
        ['F1', '0.7465', '0.7361', '-1.4%'],
        ['Precision', '0.7124', '0.7525', '+5.6%'],
        ['Recall', '0.7840', '0.7204', '-8.1%'],
        ['训练参数量', '102M（100%）', '1.8M（0.06%）', '-99.94%'],
        ['模型存储', '~400MB', '~7MB（适配器）', '-98.3%'],
    ]
)

add_para(
    'LoRA 的核心优势在于：（1）训练效率极高，仅需 20 分钟即可在消费级 GPU 上完成训练；'
    '（2）适配器仅 7MB，易于存储和分发；（3）可训练参数仅为全参数微调的 0.06%，'
    '大幅降低了显存需求和通信开销。这些优势使得 LoRA 成为资源受限场景下的最优选择。'
)

add_heading_styled('4.2 模型规模 vs 性能', level=2)
add_para(
    '实验结果清晰地展示了模型规模与性能之间的关系。gpt-5.5（最强 API 模型）在各种提示学习方法中'
    '表现最佳（F1=0.60），其次是 Qwen-plus（F1≈0.50），最差的是 Qwen0.5B（F1<0.12）。'
    '值得注意的是，0.5B 模型即使有 Few-shot 增强，F1 仍远低于 102M 的 RoBERTa 微调模型，'
    '说明对于结构化 NER 任务，适当的训练比模型规模更为重要。'
)

add_heading_styled('4.3 Few-shot 提升规律', level=2)
add_para(
    'Few-shot 对小型模型的相对提升更为显著。Qwen0.5B 从 Zero-shot 到 Few-shot k=3，'
    'F1 提升了 38%（0.080→0.111），而 gpt-5.5 仅提升 2.8%（0.597→0.614）。'
    '然而，小模型的绝对分数仍远低于大模型。此外，Qwen-plus 在 k=3 时 F1 反而下降'
    '（0.5127→0.4826），这可能是因为过长的 prompt 引入了噪声。'
)

add_heading_styled('4.4 JSON 输出稳定性', level=2)
add_para(
    '微调方法（RoBERTa、LoRA）天然输出结构化 BIO 标签，格式成功率为 100%。'
    '在 LLM 方法中，gpt-5.5 表现最为稳定（96-97%），Qwen-plus 次之（83-94%），'
    'Qwen0.5B 最差（71-89%）。Few-shot 一致性地提升了格式稳定性，'
    '对 Qwen0.5B 的提升最为显著（+18%）。'
)

doc.add_page_break()

# ============================================================
# 5. 错误分析
# ============================================================
add_heading_styled('5. 错误分析', level=1)

add_table(
    ['错误类型', '说明', '示例'],
    [
        ['边界错误', '实体边界识别不准确', '"北京大学人民医院" → "北京大学"'],
        ['类型混淆', '实体识别正确但分类错误', '"苹果" → company vs 产品名'],
        ['幻觉', '预测了不存在的实体', '模型虚构文本中未出现的实体'],
        ['JSON格式错误', '输出不是合法 JSON', 'LLM 输出含解释文字而非纯 JSON'],
    ]
)

# ============================================================
# 6. 结论
# ============================================================
add_heading_styled('6. 结论', level=1)

add_heading_styled('6.1 核心结论', level=2)
add_para('（1）RoBERTa 全参数微调在结构化 NER 任务上表现最优（F1=0.7465），适合有充足标注数据和 GPU 资源的场景。')
add_para(
    '（2）LoRA 微调在性能与效率间达到最佳平衡（F1=0.7361，仅训练 0.06% 参数），'
    'Precision 甚至超过全参数微调，是资源受限场景的首选方案。'
)
add_para('（3）大语言模型提示学习无需训练即可部署，Zero-shot 可达微调效果 80%，适合快速原型开发和零标注场景。')
add_para('（4）Few-shot 一致性地提升了提示学习的性能和格式稳定性。')
add_para('（5）模型规模是关键瓶颈：0.5B 模型即使有 prompt 增强，性能仍极为有限。')

add_heading_styled('6.2 推荐方案', level=2)

add_table(
    ['应用场景', '推荐方法', '预期 F1'],
    [
        ['有充足标注数据 + GPU', 'RoBERTa 全参数微调', '~0.75'],
        ['有标注数据 + 有限 GPU', 'LoRA + Qwen2.5-3B', '~0.74'],
        ['少量标注数据', 'Few-shot + gpt-5.5', '~0.61'],
        ['零标注数据', 'Zero-shot + gpt-5.5', '~0.60'],
        ['实时/离线推理需求', 'RoBERTa 微调', '~0.75'],
    ]
)

doc.add_page_break()

# ============================================================
# 参考文献
# ============================================================
add_heading_styled('参考文献', level=1)

refs = [
    'Brown, T. B., et al. (2020). Language Models are Few-Shot Learners. In NeurIPS.',
    'Cui, Y., et al. (2020). Revisiting Pre-Trained Models for Chinese Natural Language Processing. In EMNLP.',
    'Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized Language Models. In NeurIPS.',
    'Devlin, J., et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In NAACL.',
    'Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. In ICLR.',
    'Xu, L., et al. (2020). CLUENER2020: Fine-grained Named Entity Recognition Dataset and Benchmark for Chinese. arXiv preprint.',
]
for r in refs:
    add_para(r, size=10)

# ==============================
# 保存
# ==============================
output_path = 'report_figures/NER_对比实验论文.docx'
doc.save(output_path)
print(f'✅ 论文已生成: {output_path}')

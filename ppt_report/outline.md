# 中文细粒度 NER 对比实验汇报 PPT 大纲（草稿）

> 当前阶段：大纲确认草稿。尚未生成 slide images、deck_spec.json、speech.md 或 PPTX。
> 建议页数：10 页。汇报对象：课程/项目答辩场景。
> 模板方向：沿用项目现有 `generate_ppt.py` 的深色科技汇报模板，深色背景、蓝色标题栏、白色正文、指标卡、对比表和实验图表混排。

## Slide 1: 封面
- 标题：中文细粒度命名实体识别（NER）对比实验
- 副标题：RoBERTa 全参数微调 vs LLM Prompting vs LoRA 参数高效微调
- 关键信息：CLUENER2020；10 类实体；11 组对比实验；2026-06-18
- 视觉想法：深色背景、蓝色强调线、中心大标题
- 布局角色：cover
- Required images: 无

## Slide 2: 项目工程与系统目标
- 说明工程目标：构建统一 NER 实验系统，对比小模型微调、大模型提示学习、LoRA 微调
- 工程模块：`data/`、`roberta_baseline/`、`llm_prompting/`、`llm_lora/`、`utils/`、`results/`、`report_figures/`
- 系统能力：数据转换、模型训练/推理、统一实体级 F1、JSON 解析校验、可视化报告生成
- 汇报重点：方法差异、实验结果、错误分析、场景建议
- 视觉想法：左侧工程树，右侧流程/能力矩阵
- 布局角色：architecture / project overview
- Required images: 无

## Slide 3: 实验设计与数据集
- 数据集：CLUENER2020 中文细粒度 NER benchmark
- 实体类别：name、company、address、game、government、movie、organization、position、scene、book
- 数据规模：训练 8,000；验证 1,000；测试 1,074；平均长度约 37 字/条
- 评估指标：实体级 Precision、Recall、F1；LLM JSON 成功率；推理耗时
- 视觉想法：数据集信息卡 + 指标定义小卡片
- 布局角色：concept explanation / setup
- Required images: 无

## Slide 4: 三类方法与实现路径
- RoBERTa 全参数微调：`hfl/chinese-roberta-wwm-ext`，BIO 标签，TokenClassification
- LLM Prompting：Zero-shot / Few-shot，统一 JSON 输出约束，覆盖 GPT-5.5、Qwen-plus、Qwen2.5-0.5B
- LoRA 微调：Qwen2.5-3B-Instruct，r=8、alpha=16、dropout=0.05，目标模块 `q_proj`、`v_proj`
- 统一评估：`utils/metrics.py` 将预测和标准答案归一化为实体集合计算 F1
- 视觉想法：三列方法对比，底部统一评估管线
- 布局角色：process / comparison
- Required images: 无

## Slide 5: 总体结果对比
- RoBERTa 全参微调最高：F1=0.7465
- LoRA 接近最优：F1=0.7361，仅低 0.0104
- GPT-5.5 Few-shot k=3：F1=0.6137，是 Prompting 方法中最优
- Qwen0.5B 受模型规模限制，F1 低于 0.12
- 视觉想法：全宽 F1 柱状图 + 顶部三条关键结论
- 布局角色：data evidence
- Required images:
  - 主证据图；strict input asset；保留柱状图数值、标签、图例和颜色。

    ![F1 comparison](../report_figures/fig1_f1_comparison.png)

## Slide 6: Precision / Recall / F1 多指标对比
- RoBERTa 召回最高：Recall=0.7840
- LoRA 精确率最高：Precision=0.7525
- 微调方法在结构化 NER 上明显领先 Prompting
- GPT-5.5 具备无训练可用性，但仍低于微调体系
- 视觉想法：左侧 Top5 PRF 图，右侧指标解读
- 布局角色：data evidence / comparison
- Required images:
  - 主证据图；strict input asset；保留 PRF 三指标、方法标签和图例。

    ![PRF comparison](../report_figures/fig2_prf_comparison.png)

## Slide 7: LoRA 深度分析：效率与性能平衡
- LoRA 仅训练 1,843,200 / 3,087,781,888 参数，约 0.0597%
- F1=0.7361，接近 RoBERTa；Precision=0.7525，超过 RoBERTa
- 适配器约 7MB，部署和迁移成本低
- 结论：资源受限但有标注数据时，LoRA 是性价比最优路径
- 视觉想法：四个指标卡 + 雷达图
- 布局角色：deep dive / data evidence
- Required images:
  - 主证据图；strict input asset；保留雷达图维度、刻度和图例。

    ![LoRA vs RoBERTa radar](../report_figures/fig6_lora_vs_roberta_radar.png)

## Slide 8: 实体类型差异与错误来源
- RoBERTa 在 name 上最高：F1=0.8806
- address 最难：F1=0.5988，原因是跨度大、边界变化多
- 常见错误：边界错误、类型混淆、幻觉、JSON 格式错误
- 视觉想法：实体类型表现图 + 错误类型四象限
- 布局角色：error analysis / data evidence
- Required images:
  - 主证据图；strict input asset；保留各实体类型指标、难度标注和颜色。

    ![Entity analysis](../report_figures/fig3_entity_analysis.png)

## Slide 9: Prompting 分析：Few-shot 与格式稳定性
- GPT-5.5 随 k 增加稳定提升：Zero-shot 0.5969 → k=3 0.6137
- Qwen0.5B 相对提升明显，但绝对 F1 仍低
- Qwen-plus k=3 下降，可能由更长 prompt 引入噪声
- JSON 成功率：微调方法 100%，GPT-5.5 96-97%，Qwen0.5B 71-89%
- 视觉想法：Few-shot 折线图 + JSON 成功率图并列
- 布局角色：data evidence / discussion
- Required images:
  - 左侧证据图；strict input asset；保留折线数值、模型标签和 k 值。

    ![Few-shot impact](../report_figures/fig4_fewshot_impact.png)

  - 右侧证据图；strict input asset；保留 JSON 成功率标签、百分比和图例。

    ![JSON success](../report_figures/fig5_json_success.png)

## Slide 10: 结论与推荐方案
- 核心结论 1：有充足标注数据时，RoBERTa 全参微调仍是结构化 NER 最强基线
- 核心结论 2：LoRA 以极少训练参数接近全参微调，是资源受限场景首选
- 核心结论 3：Prompting 适合快速原型和少/零标注场景，但稳定性与性能仍受模型规模限制
- 场景推荐：充足数据+GPU 选 RoBERTa；有限 GPU 选 LoRA；少样本/零样本选 GPT-5.5 Prompting
- 视觉想法：结论三卡片 + 场景推荐表 + Q&A 收尾
- 布局角色：summary / recommendation
- Required images: 无

## Source Summary
- 主要报告来源：`paper_full_report.md`、`nlp_final_report.md`、`results/*.json`
- 主要代码模块：`roberta_baseline/`、`llm_prompting/`、`llm_lora/`、`utils/`
- 主要图表来源：`report_figures/fig1_f1_comparison.png` 至 `fig7_scale_vs_performance.png`

## Asset Mapping To Confirm
- Slide 5: `report_figures/fig1_f1_comparison.png`
- Slide 6: `report_figures/fig2_prf_comparison.png`
- Slide 7: `report_figures/fig6_lora_vs_roberta_radar.png`
- Slide 8: `report_figures/fig3_entity_analysis.png`
- Slide 9: `report_figures/fig4_fewshot_impact.png` + `report_figures/fig5_json_success.png`


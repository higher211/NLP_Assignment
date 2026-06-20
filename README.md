# 中文细粒度命名实体识别（NER）对比实验

## 项目概述

本系统对**中文细粒度 NER** 的三种主流方法进行了系统性对比实验：
1. **RoBERTa 全参数微调** — 小模型 baseline
2. **LLM 提示学习**（Zero-shot / Few-shot）— 无需训练
3. **LoRA 参数高效微调** — PEFT 方法

使用 **CLUENER2020** 数据集，覆盖 6 个模型、11 组实验。

---

## 文件说明

### 根目录文件

| 文件 | 类型 | 说明 |
|------|------|------|
| `nlp_ner_pipeline.py` | 🚀 **交付文件** | **单文件完整工程**，汇总全部核心代码。支持 CLI 一键运行所有实验 |
| `requirements.txt` | 📦 依赖 | Python 包依赖列表 |
| `README.md` | 📖 本文 | 项目说明 |
| `run_all_llm.py` | 🧪 实验 | 一键运行全部 LLM 提示学习实验（需 API key） |
| `run_api_proxy.py` | 🧪 实验 | 通过第三方 API 代理运行 GPT-5.5 NER 实验 |
| `run_llm_local.py` | 🧪 实验 | 本地 CPU 运行 Qwen2.5-0.5B NER 实验 |
| `run_qwen_api.py` | 🧪 实验 | 通过阿里百炼 API 运行 Qwen-plus NER 评估 |
| `generate_paper_results.py` | 📊 报告 | 汇总所有实验结果，生成 Markdown 报告和对比图表 |

### 论文 / 报告生成（独立脚本）

| 文件 | 类型 | 说明 |
|------|:----:|------|
| `generate_charts.py` | 📊 图表 | 生成 7 张数据对比图 |
| `generate_doc.py` | 📄 论文 | Word 版实验报告 |
| `generate_nature_paper.py` | 📄 论文 | Nature 风格完整论文 |
| `generate_revised_paper.py` | 📄 论文 | 学术审查修改版论文 |
| `generate_ppt.py` | 📽️ PPT | 答辩汇报 PPT（10 页） |
| `insert_charts_to_docx.py` | 🔧 工具 | 图表插入论文 |
| `insert_charts_revised.py` | 🔧 工具 | 图表插入修改版论文 |

### 数据 (`data/`)

| 路径 | 说明 |
|------|------|
| `data/raw/train/val/test.jsonl` | 原始数据集（8:1:1 划分） |
| `data/processed/*_instruction.jsonl` | 指令微调格式 |
| `data/processed/*_bio.jsonl` | BIO 标签格式 |

### 结果 (`results/`)

| 文件 | 说明 |
|------|------|
| `results/roberta/roberta.json` | RoBERTa 结果（F1=0.7465） |
| `results/llm_api_proxy_results.json` | GPT-5.5 结果 |
| `results/llm_local_results.json` | Qwen0.5B 结果 |
| `results/qwen_api_results.json` | Qwen-plus 结果 |
| `results/lora_eval.json` | LoRA 结果（F1=0.7361） |
| `results/final_report.md` | 自动生成的实验报告 |

### 图表 (`report_figures/`)

| 文件 | 说明 |
|------|------|
| `fig1_f1_comparison.png` ~ `fig7_scale_vs_performance.png` | 7 张数据对比图 |
| `NER_对比实验汇报.pptx` | 答辩 PPT |
| `NER_系统性对比论文_修改版_含图.docx` | 🎯 最终版论文（含图） |

### 核心代码模块

| 目录 | 说明 |
|------|------|
| `utils/` | 共享工具（指标、数据转换、日志） |
| `roberta_baseline/` | RoBERTa 训练与评估 |
| `llm_prompting/` | LLM 提示学习 |
| `llm_lora/` | LoRA 微调（含 Colab 笔记本） |

---

## 实验结果摘要

| 方法 | 模型 | F1 | 训练方式 |
|------|------|:----:|:---------:|
| RoBERTa（全参微调） | 102M | **0.7465** | 全参数 |
| **LLM + LoRA** | **Qwen2.5-3B** | **0.7361** | **0.06% 参数** |
| GPT-5.5 Few-shot k=3 | API | 0.6137 | 无 |
| GPT-5.5 Zero-shot | API | 0.5969 | 无 |
| Qwen-plus Few-shot | API | 0.5127 | 无 |

> **核心发现**：LoRA 以仅 0.06% 的可训练参数达到 F1=0.7361，接近全参数微调。

---

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 推荐使用统一交付脚本
python nlp_ner_pipeline.py download-data
python nlp_ner_pipeline.py roberta-train
python nlp_ner_pipeline.py generate-report
python nlp_ner_pipeline.py --help  # 查看全部命令
```

### Day 5: 汇总对比 + 写报告

```bash
# 汇总对比 + 生成图表
python -c "
import json, os, glob
results = {}
for f in glob.glob('results/*.json') + glob.glob('results/**/*.json'):
    with open(f) as fp:
        data = json.load(fp)
        name = data.get('method', os.path.basename(f))
        results[name] = data
print(json.dumps(results, indent=2, ensure_ascii=False))
"
```

---

## 📊 实验矩阵

| 方法 | 训练方式 | F1(预期) | 速度 | 特点 |
|------|---------|---------|------|------|
| RoBERTa | 全参数微调 | 🟢 高 | 🚀 快 | 稳定，结构化任务强 |
| Zero-shot | 不训练 | 🟡 中低 | 🐢 慢 | 泛化强，输出不稳 |
| Few-shot | 不训练 | 🟡 中 | 🐢 慢 | 比 Zero-shot 提升 |
| LoRA | 轻量微调 | 🟢 高 | 🚀 快 | 成本性能最均衡 |

---

## 📚 参考文献

- Devlin et al., 2019. BERT
- Cui et al., 2020. RoBERTa-wwm-ext
- Brown et al., 2020. GPT-3 (In-context learning)
- Hu et al., 2021. LoRA
- Dettmers et al., 2023. QLoRA
- Xu et al., 2020. CLUENER2020

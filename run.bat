@echo off
chcp 65001 >nul
title NER 对比实验 - 一键运行

echo ╔══════════════════════════════════════════════╗
echo ║   中文细粒度 NER 对比实验 — 一键运行          ║
echo ╚══════════════════════════════════════════════╝
echo.

:: 检查 Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ 未检测到 Python，请先安装 Python 3.9+
    pause
    exit /b 1
)
echo ✅ Python 已安装
echo.

:: 检查依赖
echo [1/4] 检查并安装依赖...
pip install -r requirements.txt -q
if %errorlevel% neq 0 (
    echo ⚠️ 部分依赖安装失败，请手工运行: pip install -r requirements.txt
)
echo ✅ 依赖检查完成
echo.

:: 下载数据
echo [2/4] 下载 CLUENER2020 数据集...
python nlp_ner_pipeline.py download-data
if %errorlevel% neq 0 (
    echo ⚠️ 数据下载失败，请检查网络连接
)
echo ✅ 数据下载完成
echo.

:: 运行简易推理演示
echo [3/4] 运行推理演示...
python -c "
import sys; sys.path.insert(0, '.')
from nlp_ner_pipeline import *
print('\n📝 推理演示：使用预训练模型进行实体识别')
print('─' * 40)

# 加载 RoBERTa 模型（如果存在）
import os
model_path = 'results/roberta/final'
if os.path.exists(model_path):
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    import torch
    tokenizer = AutoTokenizer.from_pretrained('hfl/chinese-roberta-wwm-ext')
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    test_texts = [
        '张三在北京大学学习计算机科学',
        '腾讯在深圳发布了新款AI产品',
        '故宫博物院位于北京市中心',
    ]
    for text in test_texts:
        inputs = tokenizer(list(text), is_split_into_words=True, return_tensors='pt').to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        preds = outputs.logits.argmax(dim=2).squeeze(0).cpu().tolist()
        word_ids = inputs.word_ids()

        entities = []
        i = 0
        while i < len(preds):
            if word_ids[i] is None: i += 1; continue
            label = ID2LABEL.get(preds[i], 'O')
            if label.startswith('B-'):
                etype = label[2:]; start = word_ids[i]; j = i + 1
                while j < len(preds):
                    if word_ids[j] is None: j += 1; continue
                    if ID2LABEL.get(preds[j], 'O') == f'I-{etype}': j += 1
                    else: break
                end = word_ids[j-1] if j > i+1 else start
                entities.append(f'{text[start:end+1]}({TYPE_ZH.get(etype,etype)})')
                i = j
            else: i += 1
        print(f'  文本: {text}')
        print(f'  实体: {entities}')
else:
    print('  模型文件未找到，请先运行: python nlp_ner_pipeline.py roberta-train')
    print('  使用轻量模式演示:')
    from utils.metrics import parse_llm_response
    print('  LLM 解析器测试: ', parse_llm_response('[{\"entity\":\"张三\",\"type\":\"name\"}]'))
"
echo ✅ 推理演示完成
echo.

:: 生成报告
echo [4/4] 生成实验报告...
python nlp_ner_pipeline.py generate-report
echo ✅ 报告已生成
echo.

echo ╔══════════════════════════════════════════════╗
echo ║   🎉 一键运行完成！                           ║
echo ║                                              ║
echo ║   后续可执行命令：                            ║
echo ║   python nlp_ner_pipeline.py --help          ║
echo ║   python nlp_ner_pipeline.py roberta-train   ║
echo ║   python nlp_ner_pipeline.py llm-local       ║
echo ╚══════════════════════════════════════════════╝
echo.
pause

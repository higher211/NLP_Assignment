#!/usr/bin/env python3
"""
====================================================================
 NLP Assignment — 中文细粒度命名实体识别（NER）对比实验完整工程
====================================================================
 统一交付文件，包含全部核心代码模块。

 使用方法：
   运行 run.bat                       一键运行（数据下载 + 推理 + 报告）
   python nlp_ner_pipeline.py --help          查看所有命令
   python nlp_ner_pipeline.py roberta-train    训练 RoBERTa
   python nlp_ner_pipeline.py roberta-eval     评估 RoBERTa
   python nlp_ner_pipeline.py llm-api          运行 API 提示学习
   python nlp_ner_pipeline.py llm-local        运行本地 CPU 推理
   python nlp_ner_pipeline.py qwen-api         运行 Qwen API 评估
   python nlp_ner_pipeline.py generate-report  生成最终报告
   python nlp_ner_pipeline.py run-all          一键运行全部实验
====================================================================
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys, json, re, time, random, argparse
from typing import List, Dict, Optional, Tuple, Set
from collections import Counter


# ╔══════════════════════════════════════════════════════════════════╗
# ║  第一部分：共享工具模块                                          ║
# ╚══════════════════════════════════════════════════════════════════╝

# ─────────────────────────────────────────────
# 1.1 标签定义（全局统一）
# ─────────────────────────────────────────────

LABEL_LIST = [
    "O",
    "B-name", "I-name",
    "B-company", "I-company",
    "B-address", "I-address",
    "B-game", "I-game",
    "B-government", "I-government",
    "B-movie", "I-movie",
    "B-organization", "I-organization",
    "B-position", "I-position",
    "B-scene", "I-scene",
]
LABEL2ID = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

TYPE_ZH = {
    "name": "人名", "company": "公司", "address": "地址",
    "game": "游戏", "government": "政府", "movie": "电影",
    "organization": "组织", "position": "职位", "scene": "场景", "book": "书籍",
}

DATASET_LABELS = [
    'O', 'B-address', 'B-book', 'B-company', 'B-game', 'B-government',
    'B-movie', 'B-name', 'B-organization', 'B-position', 'B-scene',
    'I-address', 'I-book', 'I-company', 'I-game', 'I-government',
    'I-movie', 'I-name', 'I-organization', 'I-position', 'I-scene',
]
ID2TAG = {i: tag for i, tag in enumerate(DATASET_LABELS)}

# ─────────────────────────────────────────────
# 1.2 日志工具
# ─────────────────────────────────────────────

class Logger:
    """简单日志记录器。"""
    _instances = {}

    @classmethod
    def get(cls, name: str = "NER") -> 'Logger':
        if name not in cls._instances:
            cls._instances[name] = Logger(name)
        return cls._instances[name]

    def __init__(self, name: str):
        self.name = name

    def info(self, msg: str):
        print(f"[{self.name}] {msg}")

    def warn(self, msg: str):
        print(f"[{self.name}] ⚠️ {msg}")

    def error(self, msg: str):
        print(f"[{self.name}] ❌ {msg}")

logger = Logger.get()


# ─────────────────────────────────────────────
# 1.3 数据格式转换
# ─────────────────────────────────────────────

def load_jsonl(path: str) -> List[Dict]:
    """加载 JSONL 文件。"""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def download_cluener(save_dir: str = "data/raw", seed: int = 42,
                     val_ratio: float = 0.1, test_ratio: float = 0.1):
    """从 HuggingFace 下载 CLUENER2020 并保存为 JSONL。"""
    try:
        from datasets import load_dataset as hf_load_dataset
    except ImportError:
        print("❌ 请安装 datasets: pip install datasets")
        return

    os.makedirs(save_dir, exist_ok=True)
    ds = hf_load_dataset("RICAR03/cluener2020", split="train")
    data = list(ds)
    random.seed(seed)
    random.shuffle(data)

    total = len(data)
    val_end = int(total * val_ratio)
    test_end = val_end + int(total * test_ratio)
    splits = {
        "train": data[test_end:],
        "validation": data[:val_end],
        "test": data[val_end:test_end],
    }

    for split_name, split_data in splits.items():
        save_path = os.path.join(save_dir, f"{split_name}.jsonl")
        with open(save_path, "w", encoding="utf-8") as f:
            for item in split_data:
                tokens = item["tokens"]
                ner_tags = item["ner_tags"]
                text = "".join(tokens)
                entities = []
                i = 0
                while i < len(ner_tags):
                    tag_str = ID2TAG.get(ner_tags[i], "O")
                    if tag_str.startswith("B-"):
                        ent_type = tag_str[2:]
                        ent_text = tokens[i]
                        j = i + 1
                        while j < len(ner_tags):
                            next_tag = ID2TAG.get(ner_tags[j], "O")
                            if next_tag == f"I-{ent_type}":
                                ent_text += tokens[j]
                                j += 1
                            else:
                                break
                        entities.append({"entity": ent_text, "type": ent_type})
                        i = j
                    else:
                        i += 1
                record = {"text": text, "entities": entities}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  ✓ {split_name}: {len(split_data)} 条 → {save_path}")

    print(f"\n总计: {total} 条 | train: {len(splits['train'])} / "
          f"val: {len(splits['validation'])} / test: {len(splits['test'])}")


def convert_to_bio(text: str, entities: List[Dict]) -> List[str]:
    """将实体列表转换为字符级 BIO 标签。"""
    labels = ["O"] * len(text)
    rev_map = {v: k for k, v in TYPE_ZH.items()}
    for ent in entities:
        entity_text = ent["entity"]
        eng_type = rev_map.get(ent["type"], ent["type"])
        start = 0
        while start < len(text):
            pos = text.find(entity_text, start)
            if pos == -1:
                break
            if labels[pos] == "O":
                labels[pos] = f"B-{eng_type}"
                for k in range(1, len(entity_text)):
                    if pos + k < len(text):
                        labels[pos + k] = f"I-{eng_type}"
            start = pos + 1
    return labels


def convert_to_instruction(text: str, entities: List[Dict]) -> Dict:
    """将 NER 数据转换为指令微调格式。"""
    zh_entities = [{"entity": e["entity"], "type": TYPE_ZH.get(e["type"], e["type"])}
                   for e in entities]
    return {
        "instruction": "请抽取文本中所有命名实体，以JSON数组格式返回，每个实体包含entity（实体文本）和type（实体类别）。",
        "input": text,
        "output": json.dumps(zh_entities, ensure_ascii=False),
    }


def prepare_lora_data(raw_dir: str = "data/raw", output_dir: str = "data/processed"):
    """准备 LoRA 训练/验证/测试数据。"""
    os.makedirs(output_dir, exist_ok=True)
    for raw_name in ["train", "validation", "test"]:
        raw_path = os.path.join(raw_dir, f"{raw_name}.jsonl")
        if not os.path.exists(raw_path):
            print(f"[!] 跳过: {raw_path}")
            continue
        data = load_jsonl(raw_path)
        out_path = os.path.join(output_dir, f"{raw_name}_instruction.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for item in data:
                record = convert_to_instruction(item["text"], item.get("entities", []))
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  ✓ {raw_name}: {len(data)} 条 → {out_path}")


# ─────────────────────────────────────────────
# 1.4 评估指标
# ─────────────────────────────────────────────

def normalize(pred: List[Dict]) -> Set[Tuple[str, str]]:
    """将实体列表转为 (entity, type) 集合。"""
    return set((e["entity"].strip(), e["type"].strip())
               for e in pred if isinstance(e, dict) and "entity" in e and "type" in e)


def compute_f1(preds: List[List[Dict]], golds: List[List[Dict]]) -> Dict[str, float]:
    """实体级 F1 计算。"""
    tp = fp = fn = 0
    for p, g in zip(preds, golds):
        p_set = normalize(p)
        g_set = normalize(g)
        tp += len(p_set & g_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def compute_f1_per_type(preds: List[List[Dict]], golds: List[List[Dict]]) -> Dict[str, Dict]:
    """按实体类型分别计算 F1。"""
    all_types = set()
    for p, g in zip(preds, golds):
        for e in p:
            all_types.add(e.get("type", ""))
        for e in g:
            all_types.add(e.get("type", ""))
    results = {}
    for t in sorted(all_types):
        if not t:
            continue
        tp = fp = fn = 0
        for p, g in zip(preds, golds):
            p_t = {(e["entity"], e["type"]) for e in p if e.get("type") == t}
            g_t = {(e["entity"], e["type"]) for e in g if e.get("type") == t}
            tp += len(p_t & g_t)
            fp += len(p_t - g_t)
            fn += len(g_t - p_t)
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        results[t] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
    return results


def extract_json(text: str) -> Optional[str]:
    """从 LLM 回复中提取 JSON 字符串。"""
    if not text:
        return None
    m = re.search(r'```(?:json)?\s*\n?(\[.*?\])\n?\s*```', text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r'(\[.*?\])', text, re.DOTALL)
    if m:
        return m.group(1)
    return None


def parse_llm_response(text: str) -> List[Dict]:
    """从 LLM 回复解析实体列表（支持中英文多种字段名）。"""
    if not text:
        return []

    def extract_from_list(lst):
        result = []
        for e in lst:
            if not isinstance(e, dict):
                continue
            ent = (e.get("entity") or e.get("name") or e.get("text") or
                   e.get("名称") or e.get("实体") or "")
            typ = (e.get("type") or e.get("label") or e.get("category") or
                   e.get("类型") or e.get("类别") or "")
            ent = str(ent).strip().strip('"')
            typ = str(typ).strip().strip('"')
            type_map = {
                "人名": "name", "公司": "company", "地址": "address",
                "游戏": "game", "政府": "government", "电影": "movie",
                "组织": "organization", "职位": "position", "场景": "scene",
                "书籍": "book", "PERSON": "name", "ORG": "organization",
                "GPE": "address", "LOC": "address",
            }
            typ = type_map.get(typ, typ)
            if ent and typ:
                result.append({"entity": ent, "type": typ})
        return result

    json_str = extract_json(text)
    if json_str is None:
        return []

    try:
        data = json.loads(json_str)
        if isinstance(data, list):
            return extract_from_list(data)
        if isinstance(data, dict):
            for key in ["entities", "results", "predictions", "ner", "output"]:
                items = data.get(key, [])
                if isinstance(items, list) and items:
                    return extract_from_list(items)
    except json.JSONDecodeError:
        pass
    return []


def check_json_validity(text: str) -> bool:
    """检查 LLM 输出是否为合法 JSON。"""
    return extract_json(text) is not None


# ╔══════════════════════════════════════════════════════════════════╗
# ║  第二部分：RoBERTa 全参数微调管线                                ║
# ╚══════════════════════════════════════════════════════════════════╝

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer, AutoModelForTokenClassification,
        TrainingArguments, Trainer, DataCollatorForTokenClassification,
        AdamW, get_linear_schedule_with_warmup,
    )
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class RoBERTaNERDataset(Dataset):
    """RoBERTa NER 数据集。"""

    def __init__(self, data_path: str, tokenizer, label2id: Dict,
                 max_length: int = 128, max_samples: Optional[int] = None):
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_length = max_length
        self.data = load_jsonl(data_path)
        if max_samples:
            self.data = self.data[:max_samples]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        text = item["text"]
        entities = item.get("entities", [])
        bio_labels = convert_to_bio(text, entities)
        label_ids = [self.label2id.get(l, 0) for l in bio_labels]

        encoding = self.tokenizer(
            list(text),
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        word_ids = encoding.word_ids()
        aligned_labels = [-100] * len(encoding["input_ids"][0])
        for i, word_id in enumerate(word_ids):
            if word_id is not None and word_id < len(label_ids):
                aligned_labels[i] = label_ids[word_id]

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }


class RoBERTaNERModel(nn.Module):
    """RoBERTa NER 模型封装。"""

    def __init__(self, model_name: str = "hfl/chinese-roberta-wwm-ext",
                 num_labels: int = len(LABEL_LIST)):
        super().__init__()
        from transformers import AutoModelForTokenClassification
        self.bert = AutoModelForTokenClassification.from_pretrained(
            model_name, num_labels=num_labels
        )
        self.num_labels = num_labels

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask, labels=labels)


def train_roberta(data_dir: str = "data/raw", output_dir: str = "results/roberta",
                  num_epochs: int = 10, batch_size: int = 16,
                  learning_rate: float = 2e-5, max_samples: Optional[int] = None):
    """训练 RoBERTa NER 模型。"""
    if not HAS_TORCH:
        print("❌ 需要 PyTorch: pip install torch transformers")
        return

    logger.info("=" * 50)
    logger.info("RoBERTa NER 训练")
    logger.info("=" * 50)

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    model_name = "hfl/chinese-roberta-wwm-ext"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(LABEL_LIST)
    ).to(device)

    train_dataset = RoBERTaNERDataset(
        os.path.join(data_dir, "train.jsonl"), tokenizer, LABEL2ID,
        max_samples=max_samples
    )
    eval_dataset = RoBERTaNERDataset(
        os.path.join(data_dir, "validation.jsonl"), tokenizer, LABEL2ID,
        max_samples=max(50, max_samples // 10) if max_samples else 200
    )

    logger.info(f"训练集: {len(train_dataset)}, 验证集: {len(eval_dataset)}")
    logger.info(f"标签数: {model.config.num_labels}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        logging_steps=50,
        save_steps=500,
        evaluation_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        no_cuda=not torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
    )

    logger.info("开始训练...")
    start_time = time.time()
    trainer.train()
    train_time = time.time() - start_time
    logger.info(f"训练完成，耗时: {train_time:.1f} 秒")

    final_path = os.path.join(output_dir, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"模型已保存: {final_path}")

    return {"training_time_seconds": round(train_time, 2)}


def evaluate_roberta(model_path: str = "results/roberta/final",
                     data_path: str = "data/raw/test.jsonl",
                     output_path: str = "results/roberta/roberta.json"):
    """评估 RoBERTa 模型。"""
    if not HAS_TORCH:
        print("❌ 需要 PyTorch")
        return

    logger.info("=" * 50)
    logger.info("RoBERTa NER 评估")
    logger.info("=" * 50)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "hfl/chinese-roberta-wwm-ext"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_path).to(device)
    model.eval()

    test_data = load_jsonl(data_path)
    logger.info(f"测试集: {len(test_data)} 条")

    all_preds, all_golds = [], []
    for item in test_data:
        text = item["text"]
        entities = item.get("entities", [])
        all_golds.append(entities)

        inputs = tokenizer(list(text), is_split_into_words=True,
                           return_tensors="pt", truncation=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        predictions = outputs.logits.argmax(dim=2).squeeze(0).cpu().tolist()
        word_ids = inputs.word_ids()

        pred_entities = []
        i = 0
        while i < len(predictions):
            if word_ids[i] is None:
                i += 1
                continue
            label_id = predictions[i]
            label = ID2LABEL.get(label_id, "O")
            if label.startswith("B-"):
                etype = label[2:]
                start_idx = word_ids[i]
                j = i + 1
                while j < len(predictions):
                    if word_ids[j] is None:
                        j += 1
                        continue
                    next_label = ID2LABEL.get(predictions[j], "O")
                    if next_label == f"I-{etype}":
                        j += 1
                    else:
                        break
                end_idx = word_ids[j - 1] if j > i + 1 else start_idx
                ent_text = text[start_idx:end_idx + 1]
                pred_entities.append({
                    "entity": ent_text,
                    "type": TYPE_ZH.get(etype, etype),
                })
                i = j
            else:
                i += 1
        all_preds.append(pred_entities)

    metrics = compute_f1(all_preds, all_golds)
    per_type = compute_f1_per_type(all_preds, all_golds)

    logger.info(f"\n📊 RoBERTa 测试结果:")
    logger.info(f"  F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}")

    results = {
        "method": "RoBERTa Full Fine-tuning",
        "model": model_name,
        "test_results": metrics,
        "per_type": per_type,
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"结果已保存: {output_path}")
    return results


# ╔══════════════════════════════════════════════════════════════════╗
# ║  第三部分：LLM 提示学习管线                                      ║
# ╚══════════════════════════════════════════════════════════════════╝

# ─────────────────────────────────────────────
# 3.1 Prompt 模板
# ─────────────────────────────────────────────

ZERO_SHOT_PROMPT = """你是一个命名实体识别系统。

任务：从文本中抽取所有命名实体。

实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)

严格输出 JSON 数组（不要有任何解释文字）：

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


def build_zero_shot_prompt(text: str) -> str:
    return ZERO_SHOT_PROMPT.format(text=text)


def build_few_shot_prompt(text: str, k: int = 3) -> str:
    examples = FEW_SHOT_EXAMPLES[:k]
    example_strs = [f"文本：{ex['text']}\n输出：{ex['output']}" for ex in examples]
    return FEW_SHOT_PROMPT.format(examples="\n\n".join(example_strs), text=text)


# ─────────────────────────────────────────────
# 3.2 API 推理
# ─────────────────────────────────────────────

class APILLMClient:
    """OpenAI 兼容 API 客户端。"""

    def __init__(self, model: str = "gpt-4o-mini",
                 api_key: Optional[str] = None,
                 base_url: Optional[str] = None):
        self.model = model
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=api_key or os.getenv("OPENAI_API_KEY", "sk-your-key"),
                base_url=base_url or os.getenv("OPENAI_BASE_URL"),
            )
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

    def chat(self, prompt: str, max_tokens: int = 256) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()


class LocalCPUPredictor:
    """本地 CPU 推理（超小模型）。"""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        logger.info(f"加载模型: {model_name}")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, trust_remote_code=True,
            torch_dtype="auto", device_map="cpu",
        )

    def predict(self, text: str, max_new_tokens: int = 256) -> str:
        messages = [{"role": "user", "content": build_zero_shot_prompt(text)}]
        input_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                temperature=0.1, do_sample=False,
            )
        return self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()


# ─────────────────────────────────────────────
# 3.3 批量评估
# ─────────────────────────────────────────────

def evaluate_llm(predictor, test_data: List[Dict],
                 method: str = "Zero-shot", max_samples: int = 50,
                 k: Optional[int] = None) -> Dict:
    """在测试集上评估 LLM NER 性能。"""
    if max_samples:
        test_data = test_data[:max_samples]

    logger.info(f"评估 {len(test_data)} 条样本 ({method})...")

    all_preds = []
    all_golds = [d.get("entities", []) for d in test_data]
    valid_json_count = 0
    inference_times = []

    for i, item in enumerate(test_data):
        text = item["text"]
        prompt = build_few_shot_prompt(text, k=k) if k else build_zero_shot_prompt(text)

        start = time.time()
        response = predictor.chat(prompt)
        elapsed = time.time() - start
        inference_times.append(elapsed)

        entities = parse_llm_response(response)
        all_preds.append(entities)
        if entities:
            valid_json_count += 1

        if (i + 1) % 10 == 0:
            logger.info(f"  已处理 {i+1}/{len(test_data)}")

    metrics = compute_f1(all_preds, all_golds)
    json_success = valid_json_count / len(test_data)
    avg_time = sum(inference_times) / len(inference_times)

    method_name = f"Few-shot k={k}" if k else "Zero-shot"
    results = {
        "method": method_name,
        "model": predictor.model if hasattr(predictor, 'model') else getattr(predictor, 'model_name', 'unknown'),
        "samples": len(test_data),
        **metrics,
        "json_success_rate": round(json_success, 4),
        "avg_time_s": round(avg_time, 2),
        "total_time_s": round(sum(inference_times), 2),
    }
    return results


def run_all_llm_experiments(api_key: Optional[str] = None,
                             model: str = "gpt-4o-mini",
                             base_url: Optional[str] = None,
                             output_path: str = "results/llm_api_proxy_results.json",
                             max_samples: int = 100):
    """运行全部 LLM 提示学习实验（API 模式）。"""
    logger.info("=" * 50)
    logger.info("LLM 提示学习实验（API 模式）")
    logger.info("=" * 50)

    data_path = "data/raw/test.jsonl"
    if not os.path.exists(data_path):
        data_path = "data/test.jsonl"
    if not os.path.exists(data_path):
        logger.error("找不到测试数据！")
        return

    test_data = load_jsonl(data_path)[:max_samples]
    logger.info(f"测试集: {len(test_data)} 条")

    client = APILLMClient(model=model, api_key=api_key, base_url=base_url)
    experiments = []

    for method_config in [
        ("Zero-shot", None),
        ("Few-shot k=1", 1),
        ("Few-shot k=3", 3),
    ]:
        name, k = method_config
        logger.info(f"\n运行 {name}...")
        result = evaluate_llm(client, test_data, method=name, k=k)
        experiments.append(result)
        logger.info(f"  {name}: F1={result['f1']:.4f}")
        time.sleep(1)

    output = {"model": model, "experiments": experiments}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"\n结果已保存: {output_path}")
    return output


def run_local_llm_experiments(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
                               max_samples: int = 100,
                               output_path: str = "results/llm_local_results.json"):
    """运行本地 LLM 推理实验。"""
    logger.info("=" * 50)
    logger.info("本地 LLM 推理实验")
    logger.info("=" * 50)

    data_path = "data/raw/test.jsonl" if os.path.exists("data/raw/test.jsonl") else "data/test.jsonl"
    if not os.path.exists(data_path):
        logger.error("找不到测试数据！")
        return

    test_data = load_jsonl(data_path)[:max_samples]
    golds = [d.get("entities", []) for d in test_data]
    logger.info(f"测试集: {len(test_data)} 条")

    predictor = LocalCPUPredictor(model_name=model_name)
    experiments = []

    for k in [None, 1, 3]:
        method_name = "Zero-shot" if k is None else f"Few-shot k={k}"
        logger.info(f"\n{method_name}...")

        preds, valid_json, times = [], 0, []
        for item in test_data:
            prompt = build_few_shot_prompt(item["text"], k=k) if k else build_zero_shot_prompt(item["text"])
            t0 = time.time()
            resp = predictor.predict(item["text"])
            times.append(time.time() - t0)
            ents = parse_llm_response(resp)
            preds.append(ents)
            if ents:
                valid_json += 1

        metrics = compute_f1(preds, golds)
        experiments.append({
            "method": method_name, "model": model_name,
            "samples": len(test_data), **metrics,
            "json_success_rate": round(valid_json / len(test_data), 4),
            "avg_time_s": round(sum(times) / len(times), 2),
            "total_time_s": round(sum(times), 2),
        })
        logger.info(f"  F1={metrics['f1']:.4f}")

    output = {"model": model_name, "experiments": experiments}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"\n结果已保存: {output_path}")
    return output


# ╔══════════════════════════════════════════════════════════════════╗
# ║  第四部分：Qwen API 评估                                         ║
# ╚══════════════════════════════════════════════════════════════════╝

def run_qwen_api_evaluation(api_key: str = None,
                             base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
                             model: str = "qwen-plus",
                             output_path: str = "results/qwen_api_results.json",
                             max_samples: int = 100):
    """通过阿里百炼 API 运行 Qwen 评估。"""
    logger.info("=" * 50)
    logger.info(f"Qwen API NER 评估 (model={model})")
    logger.info("=" * 50)

    if not api_key or api_key.startswith("sk-你的"):
        logger.error("请设置 API Key！")
        return

    data_path = "data/raw/test.jsonl" if os.path.exists("data/raw/test.jsonl") else "data/test.jsonl"
    if not os.path.exists(data_path):
        logger.error("找不到测试数据！")
        return

    test_data = load_jsonl(data_path)[:max_samples]
    golds = [d.get("entities", []) for d in test_data]
    logger.info(f"测试集: {len(test_data)} 条")

    client = APILLMClient(model=model, api_key=api_key, base_url=base_url)

    def evaluate_one(method_name, k=None):
        logger.info(f"\n📝 {method_name}")
        preds, valid_json, times = [], 0, []
        for i, item in enumerate(test_data):
            prompt = build_few_shot_prompt(item["text"], k=k) if k else build_zero_shot_prompt(item["text"])
            t0 = time.time()
            resp = client.chat(prompt)
            times.append(time.time() - t0)
            ents = parse_llm_response(resp)
            preds.append(ents)
            if ents:
                valid_json += 1
            if (i + 1) % 10 == 0:
                rate = valid_json / (i + 1)
                logger.info(f"  [{i+1}/{len(test_data)}] {sum(times)/len(times):.2f}s/条, JSON率: {rate:.0%}")
        metrics = compute_f1(preds, golds)
        return {
            "method": method_name, "model": model,
            "samples": len(test_data), **metrics,
            "json_success_rate": round(valid_json / len(test_data), 4),
            "avg_time_s": round(sum(times) / len(times), 2),
            "total_time_s": round(sum(times), 2),
        }

    experiments = [
        evaluate_one("Zero-shot"),
        evaluate_one("Few-shot k=1", k=1),
        evaluate_one("Few-shot k=3", k=3),
    ]

    output = {"model": model, "api_base": base_url, "experiments": experiments}
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*55}")
    print(f"{'方法':<20} {'F1':<10} {'Precision':<12} {'Recall':<10} {'JSON%':<8}")
    print(f"{'-'*55}")
    for exp in experiments:
        print(f"{exp['method']:<20} {exp['f1']:<10.4f} {exp['precision']:<12.4f} "
              f"{exp['recall']:<10.4f} {exp['json_success_rate']:<8.2%}")
    print(f"{'='*55}")
    logger.info(f"结果已保存: {output_path}")
    return output


# ╔══════════════════════════════════════════════════════════════════╗
# ║  第五部分：结果汇总与报告生成                                      ║
# ╚══════════════════════════════════════════════════════════════════╝

def try_load(path: str) -> Optional[Dict]:
    """安全加载 JSON 文件。"""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def collect_all_results() -> Dict[str, Dict]:
    """收集所有实验结果。"""
    results = {}

    # RoBERTa
    roberta = try_load("results/roberta/roberta.json")
    if roberta:
        test = roberta.get("test_results", {})
        results["RoBERTa (全参微调)"] = {
            "f1": test.get("f1"), "precision": test.get("precision"),
            "recall": test.get("recall"), "json_success": 1.0,
            "train_time": roberta.get("training_time_seconds"),
            "source": "results/roberta/roberta.json",
        }

    # LLM API (gpt-5.5)
    api_results = try_load("results/llm_api_proxy_results.json")
    if api_results:
        model_name = api_results.get("model", "gpt-5.5")
        for exp in api_results.get("experiments", []):
            name = f"gpt-5.5 {exp.get('method', 'unknown')}"
            results[name] = {
                "f1": exp.get("f1"), "precision": exp.get("precision"),
                "recall": exp.get("recall"), "json_success": exp.get("json_success_rate"),
                "avg_time": exp.get("avg_time_s"), "source": "results/llm_api_proxy_results.json",
            }

    # LLM 本地 (Qwen0.5B)
    local_results = try_load("results/llm_local_results.json")
    if local_results:
        for exp in local_results.get("experiments", []):
            name = f"Qwen0.5B {exp.get('method', 'unknown')}"
            results[name] = {
                "f1": exp.get("f1"), "precision": exp.get("precision"),
                "recall": exp.get("recall"), "json_success": exp.get("json_success_rate"),
                "avg_time": exp.get("avg_time_s"), "source": "results/llm_local_results.json",
            }

    # Qwen API
    qwen_api = try_load("results/qwen_api_results.json")
    if qwen_api:
        model_name = qwen_api.get("model", "Qwen-plus")
        for exp in qwen_api.get("experiments", []):
            name = f"{model_name} {exp.get('method', 'unknown')}"
            results[name] = {
                "f1": exp.get("f1"), "precision": exp.get("precision"),
                "recall": exp.get("recall"), "json_success": exp.get("json_success_rate"),
                "avg_time": exp.get("avg_time_s"), "source": "results/qwen_api_results.json",
            }

    # LoRA
    lora_eval = try_load("results/lora_eval.json")
    if lora_eval:
        results["LLM + LoRA"] = {
            "f1": lora_eval.get("f1"), "precision": lora_eval.get("precision"),
            "recall": lora_eval.get("recall"), "json_success": lora_eval.get("json_success_rate", "N/A"),
            "source": "results/lora_eval.json",
        }

    return results


def generate_report():
    """生成最终实验报告。"""
    logger.info("=" * 55)
    logger.info("📊 结果汇总生成器")
    logger.info("=" * 55)

    results = collect_all_results()
    if not results:
        logger.warn("未找到任何实验结果！请先运行实验。")
        logger.info("  1. python nlp_ner_pipeline.py roberta-train")
        logger.info("  2. python nlp_ner_pipeline.py llm-api")
        logger.info("  3. python nlp_ner_pipeline.py llm-local")
        logger.info("  4. python nlp_ner_pipeline.py qwen-api")
        return

    logger.info(f"\n已加载 {len(results)} 组实验结果:\n")
    for name, data in sorted(results.items(), key=lambda x: x[1].get("f1", 0) or 0, reverse=True):
        f1 = data.get("f1", "N/A")
        if isinstance(f1, (int, float)):
            logger.info(f"  {name:<35} F1={f1:.4f}")

    # 生成报告文本
    lines = []
    lines.append("# 中文细粒度命名实体识别（NER）对比实验报告\n")
    lines.append("## 1. 实验设置\n")
    lines.append("| 方法 | 训练方式 | 模型 | 理论来源 |")
    lines.append("|------|---------|------|---------|")
    lines.append("| RoBERTa-wwm-ext | 全参数微调 | 102M params | Devlin et al. 2019; Cui et al. 2020 |")
    lines.append("| LLM Zero-shot | 无训练 (Prompting) | GPT-4o-mini | Brown et al. 2020 |")
    lines.append("| LLM Few-shot | 无训练 (ICL) | GPT-4o-mini | Brown et al. 2020 |")
    lines.append("| LLM + LoRA | PEFT 微调 | Qwen2.5-3B | Hu et al. 2021; Dettmers et al. 2023 |\n")
    lines.append("## 2. 实验结果\n")
    lines.append("| 方法 | F1 | Precision | Recall | JSON成功率 | 备注 |")
    lines.append("|------|----|-----------|--------|-----------|------|")

    sorted_items = sorted(
        [(k, v) for k, v in results.items() if v.get("f1") is not None],
        key=lambda x: x[1]["f1"], reverse=True,
    )
    for name, metrics in sorted_items:
        f1 = f"{metrics['f1']:.4f}" if isinstance(metrics.get("f1"), (int, float)) else "N/A"
        prec = f"{metrics['precision']:.4f}" if isinstance(metrics.get("precision"), (int, float)) else "N/A"
        rec = f"{metrics['recall']:.4f}" if isinstance(metrics.get("recall"), (int, float)) else "N/A"
        json_ok = f"{metrics['json_success']:.0%}" if isinstance(metrics.get("json_success"), (int, float)) else "N/A"
        note = ""
        if "全参" in name:
            note = "小模型 baseline"
        elif "Zero" in name:
            note = "无需训练"
        elif "Few" in name:
            note = "上下文学习"
        elif "LoRA" in name:
            note = "PEFT 微调"
        lines.append(f"| {name} | {f1} | {prec} | {rec} | {json_ok} | {note} |")

    report = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    with open("results/final_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"\n报告已保存: results/final_report.md")

    # 打印表格
    print(f"\n{'='*60}")
    print(f"{'方法':<30} {'F1':<10} {'P':<10} {'R':<10}")
    print(f"{'-'*60}")
    for name, m in sorted_items:
        f1 = m.get("f1", 0)
        p = m.get("precision", 0)
        r = m.get("recall", 0)
        if f1:
            print(f"{name:<30} {f1:<10.4f} {p:<10.4f} {r:<10.4f}")
    print(f"{'='*60}")

    return results


# ╔══════════════════════════════════════════════════════════════════╗
# ║  第六部分：LoRA 训练（Kaggle / Colab 适配）                      ║
# ╚══════════════════════════════════════════════════════════════════╝

def create_lora_model(model_name: str = "Qwen/Qwen2.5-3B-Instruct",
                      use_4bit: bool = False, cpu_mode: bool = False):
    """创建 LoRA 模型。"""
    if not HAS_TORCH:
        print("❌ 需要 PyTorch")
        return None, None

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    bnb_config = None
    if use_4bit and torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float32 if cpu_mode else torch.float16,
    )

    lora_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def train_lora(mode: str = "cpu"):
    """执行 LoRA 微调。"""
    if not HAS_TORCH:
        print("❌ 需要 PyTorch: pip install torch transformers peft")
        return

    from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq

    logger.info(f"LLM + LoRA 训练 (mode={mode})")

    CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    COLAB_MODEL = "Qwen/Qwen2.5-3B-Instruct"
    model_name = CPU_MODEL if mode == "cpu" else COLAB_MODEL
    use_4bit = mode == "colab" and torch.cuda.is_available()
    cpu_mode = mode == "cpu"

    model, tokenizer = create_lora_model(model_name, use_4bit, cpu_mode)
    if model is None:
        return

    from llm_lora.dataset import NERInstructionDataset
    config = {"max_seq_length": 256 if cpu_mode else 512,
              "batch_size": 2, "grad_accum": 4, "num_epochs": 3,
              "learning_rate": 2e-4, "max_train_samples": 200 if cpu_mode else None,
              "max_eval_samples": 50 if cpu_mode else None}

    data_dir = "data/processed"
    train_dataset = NERInstructionDataset(
        os.path.join(data_dir, "train_instruction.jsonl"), tokenizer,
        max_length=config["max_seq_length"],
        max_samples=config.get("max_train_samples"),
    )
    eval_dataset = NERInstructionDataset(
        os.path.join(data_dir, "validation_instruction.jsonl"), tokenizer,
        max_length=config["max_seq_length"],
        max_samples=config.get("max_eval_samples"),
    )

    logger.info(f"训练集: {len(train_dataset)} | 验证集: {len(eval_dataset)}")

    args = TrainingArguments(
        output_dir="results/lora",
        num_train_epochs=config["num_epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        learning_rate=config["learning_rate"],
        warmup_ratio=0.03, logging_steps=10, save_steps=200,
        evaluation_strategy="steps", eval_steps=200,
        save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", no_cuda=not torch.cuda.is_available(),
        fp16=torch.cuda.is_available(), remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding=True, label_pad_token_id=-100),
    )

    logger.info("开始训练...")
    trainer.train()
    final_path = "results/lora/final"
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    logger.info(f"模型已保存: {final_path}")
    return {"method": "LLM + LoRA", "base_model": model_name, "mode": mode,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


# ╔══════════════════════════════════════════════════════════════════╗
# ║  主入口                                                         ║
# ╚══════════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(
        description="NER 对比实验完整工程 — 一键运行全部实验",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例命令:
  # 数据准备
  %(prog)s download-data        下载 CLUENER2020 数据集
  %(prog)s prepare-lora-data    准备 LoRA 训练数据

  # RoBERTa
  %(prog)s roberta-train        训练 RoBERTa 模型
  %(prog)s roberta-eval         评估 RoBERTa 模型

  # LLM 提示学习
  %(prog)s llm-api              运行 API 提示学习实验
  %(prog)s llm-local            运行本地 CPU 推理实验
  %(prog)s qwen-api             运行 Qwen API 评估

  # LoRA
  %(prog)s lora-train --mode cpu   本地 CPU 模式训练 LoRA

  # 汇总
  %(prog)s generate-report      生成实验报告
  %(prog)s run-all              一键运行全部可用的实验
        """
    )
    parser.add_argument("command", nargs="?", default="help",
                        help="命令: download-data | prepare-lora-data | roberta-train | roberta-eval | "
                             "llm-api | llm-local | qwen-api | lora-train | generate-report | run-all")
    parser.add_argument("--mode", default="cpu", choices=["cpu", "colab"],
                        help="LoRA 训练模式 (cpu/colab)")
    parser.add_argument("--model", default="gpt-4o-mini",
                        help="API 模型名称")
    parser.add_argument("--api-key", default=None,
                        help="API Key")
    parser.add_argument("--base-url", default=None,
                        help="API Base URL")
    parser.add_argument("--samples", type=int, default=100,
                        help="评估样本数")

    args = parser.parse_args()

    if args.command == "help":
        parser.print_help()
        return

    elif args.command == "download-data":
        download_cluener()
        print("\n数据下载完成！可继续运行 prepare-lora-data。")

    elif args.command == "prepare-lora-data":
        prepare_lora_data()
        print("\nLoRA 数据准备完成！")

    elif args.command == "roberta-train":
        train_roberta()

    elif args.command == "roberta-eval":
        evaluate_roberta()

    elif args.command == "llm-api":
        run_all_llm_experiments(api_key=args.api_key, model=args.model,
                                 base_url=args.base_url, max_samples=args.samples)

    elif args.command == "llm-local":
        run_local_llm_experiments(max_samples=args.samples)

    elif args.command == "qwen-api":
        run_qwen_api_evaluation(api_key=args.api_key, max_samples=args.samples)

    elif args.command == "lora-train":
        train_lora(mode=args.mode)

    elif args.command == "generate-report":
        generate_report()

    elif args.command == "run-all":
        logger.info("=" * 50)
        logger.info("一键运行全部实验")
        logger.info("=" * 50)

        logger.info("\n[1/5] 下载数据...")
        download_cluener()
        prepare_lora_data()

        logger.info("\n[2/5] 训练 RoBERTa...")
        train_roberta()

        logger.info("\n[3/5] 本地 LLM 推理...")
        run_local_llm_experiments()

        logger.info("\n[4/5] 生成报告...")
        generate_report()

        logger.info("\n✅ 全部实验完成！")
        logger.info("   LoRA 训练请手动运行: python nlp_ner_pipeline.py lora-train")
        logger.info("   API 实验请手动运行: python nlp_ner_pipeline.py llm-api")
        logger.info("   Qwen API 实验请手动运行: python nlp_ner_pipeline.py qwen-api")

    else:
        logger.error(f"未知命令: {args.command}")
        parser.print_help()


if __name__ == "__main__":
    main()

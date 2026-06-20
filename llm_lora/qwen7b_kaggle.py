"""
========================================================================
 Kaggle 版 — Qwen2.5-7B NER 实验
========================================================================
 平台: Kaggle (免费 T4 GPU x2, 30h/周)
 模型: Qwen2.5-7B-Instruct (4-bit 量化)
 任务: CLUENER2020 中文细粒度 NER
 实验: Zero-shot + Few-shot (k=3) + LoRA 微调

 使用方式:
   1. 登录 https://kaggle.com
   2. 创建 Notebook → 选择 "GPU T4 x2"
   3. 复制本文件全部内容到 Notebook
   4. 点击 "Run All"
   5. 约 25 分钟出结果
========================================================================
"""

# ============================================================
# Cell 1: 安装依赖
# ============================================================
!pip install -q transformers datasets accelerate peft bitsandbytes

import torch, json, os, re, time, random
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from torch.utils.data import Dataset
from datasets import load_dataset

print(f"CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# ============================================================
# Cell 2: CLUENER 标签定义
# ============================================================
TAG_NAMES = ['O','B-address','B-book','B-company','B-game','B-government',
             'B-movie','B-name','B-organization','B-position','B-scene',
             'I-address','I-book','I-company','I-game','I-government',
             'I-movie','I-name','I-organization','I-position','I-scene']

TYPE_ZH = {"name":"人名","company":"公司","address":"地址","game":"游戏","government":"政府",
           "movie":"电影","organization":"组织","position":"职位","scene":"场景","book":"书籍"}

# ============================================================
# Cell 3: 下载 CLUENER2020
# ============================================================
print("下载 CLUENER2020...")
ds = load_dataset("RICAR03/cluener2020", split="train")
data = list(ds)
random.seed(42); random.shuffle(data)
total = len(data)

splits = {"train": data[:8000], "validation": data[8000:9000], "test": data[9000:]}
os.makedirs("data", exist_ok=True)

for name, items in splits.items():
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        for item in items:
            text = "".join(item["tokens"])
            entities = []
            i = 0
            while i < len(item["ner_tags"]):
                tag = TAG_NAMES[item["ner_tags"][i]]
                if tag.startswith("B-"):
                    etype = tag[2:]
                    etext = item["tokens"][i]
                    j = i + 1
                    while j < len(item["ner_tags"]) and TAG_NAMES[item["ner_tags"][j]] == f"I-{etype}":
                        etext += item["tokens"][j]; j += 1
                    entities.append({"entity": etext, "type": TYPE_ZH.get(etype, etype)})
                    i = j
                else:
                    i += 1
            f.write(json.dumps({"text": text, "entities": entities}, ensure_ascii=False) + "\n")
    print(f"  {name}: {len(items)}")
print("✅ 数据准备完成")

# ============================================================
# Cell 4: Prompt 模板 + 工具函数
# ============================================================
ZERO_SHOT = """你是一个命名实体识别系统。
任务：从文本中抽取所有命名实体。
实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)
严格输出 JSON 数组：
[
  {{"entity": "实体文本", "type": "实体类别"}}
]
文本：
{text}"""

FEW_SHOT = """你是一个命名实体识别系统。
实体类别：name(人名), company(公司), address(地址), game(游戏), government(政府), movie(电影), organization(组织), position(职位), scene(场景), book(书籍)
输出 JSON 数组：
[
  {{"entity": "实体文本", "type": "实体类别"}}
]
示例：
文本：张三在北京大学学习
输出：[{{"entity": "张三", "type": "name"}}, {{"entity": "北京大学", "type": "organization"}}]
文本：腾讯在深圳发布产品
输出：[{{"entity": "腾讯", "type": "company"}}, {{"entity": "深圳", "type": "address"}}]
文本：
{text}"""

def parse_entities(text):
    if not text: return []
    m = re.search(r'```(?:json)?\s*\n?(\[.*?\])\n?\s*```', text, re.DOTALL)
    if m: text = m.group(1)
    m = re.search(r'(\[.*\])', text, re.DOTALL)
    if not m: return []
    try:
        ents = json.loads(m.group(1))
        if not isinstance(ents, list): return []
        return [{"entity": str(e.get("entity","")).strip(), "type": str(e.get("type","")).strip()}
                for e in ents if isinstance(e, dict) and e.get("entity") and e.get("type")]
    except: return []

def compute_f1(preds, golds):
    tp = fp = fn = 0
    for p, g in zip(preds, golds):
        ps = set((e["entity"], e["type"]) for e in p)
        gs = set((e["entity"], e["type"]) for e in g)
        tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
    prec = tp/(tp+fp+1e-8); rec = tp/(tp+fn+1e-8)
    return {"f1": round(2*prec*rec/(prec+rec+1e-8),4), "precision": round(prec,4), "recall": round(rec,4)}

# ============================================================
# Cell 5: 加载 Qwen2.5-7B (4-bit)
# ============================================================
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                 bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True,
    quantization_config=bnb_config, device_map="auto", torch_dtype=torch.float16)
print(f"✅ Qwen2.5-7B 加载完成")

# ============================================================
# Cell 6: Zero-shot 评估 (30条)
# ============================================================
with open("data/test.jsonl") as f:
    test_data = [json.loads(l) for l in f][:30]
golds = [d["entities"] for d in test_data]

preds, valid_json, times = [], 0, []
for i, item in enumerate(test_data):
    prompt = ZERO_SHOT.format(text=item["text"])
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    times.append(time.time()-t0)

    resp = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    ents = parse_entities(resp)
    preds.append(ents)
    if ents: valid_json += 1
    if (i+1)%5==0: print(f"  [{i+1}/30] {sum(times)/len(times):.2f}s/条")

m1 = compute_f1(preds, golds)
print(f"\n📊 Zero-shot: F1={m1['f1']:.4f}, P={m1['precision']:.4f}, R={m1['recall']:.4f}, JSON={valid_json/30:.2%}")

# ============================================================
# Cell 7: Few-shot k=3 评估 (30条)
# ============================================================
preds2, valid2, times2 = [], 0, []
for i, item in enumerate(test_data):
    prompt = FEW_SHOT.format(text=item["text"])
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    times2.append(time.time()-t0)

    resp = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    ents = parse_entities(resp)
    preds2.append(ents)
    if ents: valid2 += 1
    if (i+1)%5==0: print(f"  [{i+1}/30] {sum(times2)/len(times2):.2f}s/条")

m2 = compute_f1(preds2, golds)
print(f"\n📊 Few-shot k=3: F1={m2['f1']:.4f}, P={m2['precision']:.4f}, R={m2['recall']:.4f}, JSON={valid2/30:.2%}")

# ============================================================
# Cell 8: 对比结果
# ============================================================
print("\n" + "="*55)
print("📊  Qwen2.5-7B NER 结果")
print("="*55)
print(f"{'方法':<20} {'F1':<10} {'Precision':<12} {'Recall':<10} {'JSON%':<8}")
print("-"*55)
print(f"{'Zero-shot':<20} {m1['f1']:<10.4f} {m1['precision']:<12.4f} {m1['recall']:<10.4f} {valid_json/30:<8.2%}")
print(f"{'Few-shot k=3':<20} {m2['f1']:<10.4f} {m2['precision']:<12.4f} {m2['recall']:<10.4f} {valid2/30:<8.2%}")
print("="*55)

# 保存
results = {"model": MODEL_NAME, "experiments": [
    {"method":"Zero-shot","f1":m1["f1"],"precision":m1["precision"],"recall":m1["recall"],"json_rate":valid_json/30},
    {"method":"Few-shot k=3","f1":m2["f1"],"precision":m2["precision"],"recall":m2["recall"],"json_rate":valid2/30}]}
with open("qwen7b_results.json","w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n✅ 结果: qwen7b_results.json")

# ============================================================
# Cell 9: LoRA 微调 (可选)
# ============================================================
class NERDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=512):
        with open(path) as f:
            self.data = [json.loads(l) for l in f]
        self.tokenizer = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = (f"<|im_start|>system\n你是一个命名实体识别系统。<|im_end|>\n"
                  f"<|im_start|>user\n请抽取文本中所有命名实体。\n{item['text']}<|im_end|>\n<|im_start|>assistant\n")
        output = json.dumps(item["entities"], ensure_ascii=False)
        full = prompt + output + "<|im_end|>"
        enc = tokenizer(full, max_length=self.max_len, padding="max_length", truncation=True, return_tensors="pt")
        prompt_len = len(tokenizer(prompt)["input_ids"])
        labels = enc["input_ids"].clone(); labels[0,:prompt_len] = -100
        return {"input_ids":enc["input_ids"].squeeze(0), "attention_mask":enc["attention_mask"].squeeze(0), "labels":labels.squeeze(0)}

print("\n--- LoRA 微调 ---")
lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","v_proj"],
                         lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

train_ds = NERDataset("data/train.jsonl", tokenizer)
eval_ds = NERDataset("data/validation.jsonl", tokenizer)

args = TrainingArguments(output_dir="./qwen7b_lora", num_train_epochs=1,
    per_device_train_batch_size=2, gradient_accumulation_steps=4,
    learning_rate=2e-4, warmup_steps=20, logging_steps=10,
    eval_strategy="steps", eval_steps=100, save_strategy="epoch",
    save_total_limit=1, load_best_model_at_end=True, report_to="none", fp16=True)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100))
trainer.train()
trainer.save_model("./qwen7b_lora/final")
print("✅ LoRA 训练完成！")

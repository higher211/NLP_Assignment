"""
Kaggle 精简版 — 仅 LoRA 微调 (Qwen2.5-3B)
===========================================
使用方法：
  1. https://kaggle.com → 创建 Notebook
  2. Settings → Accelerator → GPU T4 x2
  3. Settings → Internet → ON
  4. 把下面每个 "# Cell N" 分别粘贴到独立单元格
===========================================
"""

# ========== Cell 1: 安装依赖 ==========
""" 
!pip install -q transformers accelerate peft datasets
"""

# ========== Cell 2: 导入 + 下载 CLUENER2020 ==========
import torch, json, os, random
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset

print(f"CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}")

# 下载数据
TAG_NAMES = ['O','B-address','B-book','B-company','B-game','B-government',
             'B-movie','B-name','B-organization','B-position','B-scene',
             'I-address','I-book','I-company','I-game','I-government',
             'I-movie','I-name','I-organization','I-position','I-scene']
TYPE_ZH = {"name":"人名","company":"公司","address":"地址","game":"游戏",
           "government":"政府","movie":"电影","organization":"组织",
           "position":"职位","scene":"场景","book":"书籍"}

ds = load_dataset("RICAR03/cluener2020", split="train")
data = list(ds); random.seed(42); random.shuffle(data)
splits = {"train": data[:8000], "validation": data[8000:9000], "test": data[9000:]}
os.makedirs("data", exist_ok=True)
for name, items in splits.items():
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        for item in items:
            text = "".join(item["tokens"]); entities = []; i = 0
            while i < len(item["ner_tags"]):
                tag = TAG_NAMES[item["ner_tags"][i]]
                if tag.startswith("B-"):
                    etype = tag[2:]; etext = item["tokens"][i]; j = i + 1
                    while j < len(item["ner_tags"]) and TAG_NAMES[item["ner_tags"][j]] == f"I-{etype}":
                        etext += item["tokens"][j]; j += 1
                    entities.append({"entity": etext, "type": TYPE_ZH.get(etype, etype)})
                    i = j
                else: i += 1
            f.write(json.dumps({"text": text, "entities": entities}, ensure_ascii=False) + "\n")
    print(f"  {name}: {len(items)}")
print("✅ 数据准备完成")

# ========== Cell 3: 加载 Qwen2.5-3B (fp16) + LoRA ==========
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"  # ⚡ 3B！Kaggle T4 够用

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# fp16 模式加载（无需 bitsandbytes）
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True,
    device_map="auto", torch_dtype=torch.float16)

model.gradient_checkpointing_enable()
model.config.use_cache = False

lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","v_proj"],
                          lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
print("✅ 模型加载完成")

# ========== Cell 4: 准备数据集 ==========
class NERDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=512):
        with open(path) as f:
            self.data = [json.loads(l) for l in f]
        self.tokenizer = tokenizer; self.max_len = max_len
        print(f"  加载 {path}: {len(self.data)} 条")
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = (f"<|im_start|>system\n你是一个命名实体识别系统。<|im_end|>\n"
                  f"<|im_start|>user\n请抽取文本中所有命名实体，以JSON数组格式返回。\n"
                  f"{item['text']}<|im_end|>\n<|im_start|>assistant\n")
        output = json.dumps(item["entities"], ensure_ascii=False)
        full = prompt + output + "<|im_end|>"
        enc = self.tokenizer(full, max_length=self.max_len, padding="max_length",
                              truncation=True, return_tensors="pt")
        prompt_len = len(self.tokenizer(prompt)["input_ids"])
        labels = enc["input_ids"].clone(); labels[0,:prompt_len] = -100
        return {"input_ids":enc["input_ids"].squeeze(0),
                "attention_mask":enc["attention_mask"].squeeze(0),
                "labels":labels.squeeze(0)}

train_ds = NERDataset("data/train.jsonl", tokenizer)
eval_ds = NERDataset("data/validation.jsonl", tokenizer)
print(f"训练: {len(train_ds)}, 验证: {len(eval_ds)}")

# ========== Cell 5: 训练 (~15分钟) ==========
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq

args = TrainingArguments(
    output_dir="./lora_results",
    num_train_epochs=3,
    per_device_train_batch_size=2,     # fp16 模式，batch 调小
    gradient_accumulation_steps=4,     # 等效 batch = 8
    learning_rate=2e-4, warmup_steps=50,
    logging_steps=20, eval_strategy="epoch",
    save_strategy="epoch", save_total_limit=2,
    load_best_model_at_end=True, report_to="none",
    fp16=True,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100))
trainer.train()
trainer.save_model("./lora_results/final")
tokenizer.save_pretrained("./lora_results/final")
print("✅ 训练完成！")

# ========== Cell 6: 测试集评估 (~5分钟) ==========
import re
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True,
    torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, "./lora_results/final")
model.eval()

with open("data/test.jsonl") as f:
    test_data = [json.loads(l) for l in f]

def parse_response(text):
    if not text: return []
    m = re.search(r'```(?:json)?\s*\n?(\[.*?\])\n?\s*```', text, re.DOTALL)
    if m: text = m.group(1)
    m = re.search(r'(\[.*?\])', text, re.DOTALL)
    if not m: return []
    try:
        ents = json.loads(m.group(1))
        return [e for e in ents if isinstance(e, dict) and e.get("entity") and e.get("type")]
    except: return []

all_preds, all_golds = [], []
for i, item in enumerate(test_data[:100]):
    prompt = (f"<|im_start|>system\n你是一个命名实体识别系统。<|im_end|>\n"
              f"<|im_start|>user\n请抽取文本中所有命名实体，以JSON数组格式返回。\n"
              f"{item['text']}<|im_end|>\n<|im_start|>assistant\n")
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128, temperature=0.1,
                              do_sample=False, pad_token_id=tokenizer.pad_token_id)
    resp = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    all_preds.append(parse_response(resp))
    all_golds.append(item.get("entities", []))
    if (i+1)%20==0: print(f"  [{i+1}/100]")

tp=fp=fn=0
for p,g in zip(all_preds, all_golds):
    ps=set((e["entity"],e["type"]) for e in p)
    gs=set((e["entity"],e["type"]) for e in g)
    tp+=len(ps&gs); fp+=len(ps-gs); fn+=len(gs-ps)
prec=tp/(tp+fp+1e-8); rec=tp/(tp+fn+1e-8); f1=2*prec*rec/(prec+rec+1e-8)

print(f"\n📊 LoRA 结果 (Qwen2.5-3B, 100条):")
print(f"  Precision: {prec:.4f}")
print(f"  Recall:    {rec:.4f}")
print(f"  F1:        {f1:.4f}")

result = {"method":"LLM + LoRA","model":MODEL_NAME,"test_samples":100,
          "f1":round(f1,4),"precision":round(prec,4),"recall":round(rec,4),
          "json_success_rate":round(sum(1 for p in all_preds if p)/100,4)}
with open("lora_eval_results.json","w",encoding="utf-8") as f:
    json.dump(result,f,indent=2,ensure_ascii=False)
print(f"\n✅ 结果已保存: lora_eval_results.json")
print(f"   下载放到项目 results/lora_eval.json")

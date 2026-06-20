# 实验结果汇总

## 实验状态

- [ ] RoBERTa 训练中...
- [ ] Zero-shot（待运行，需 API key）
- [ ] Few-shot（待运行，需 API key）
- [ ] LoRA（建议 Colab 运行）

---

## 📊 表1：性能对比（跑完后填入）

| 方法 | F1 | Precision | Recall | JSON成功率 |
|------|----|-----------|--------|-----------|
| RoBERTa (全参微调) | `?` | `?` | `?` | 100% |
| LLM Zero-shot | `?` | `?` | `?` | `?` |
| LLM Few-shot (k=1) | `?` | `?` | `?` | `?` |
| LLM Few-shot (k=3) | `?` | `?` | `?` | `?` |
| LLM Few-shot (k=5) | `?` | `?` | `?` | `?` |
| LLM + LoRA | `?` | `?` | `?` | `?` |

## 📊 表2：效率对比

| 方法 | 训练时间 | 推理速度 | 显存占用 |
|------|---------|---------|---------|
| RoBERTa | ~3h | `?` 条/秒 | CPU |
| Zero-shot | 0（不训练） | `?` 条/秒 | API |
| Few-shot | 0（不训练） | `?` 条/秒 | API |
| LoRA | ~20min (Colab) | `?` 条/秒 | ~8GB |

## 📊 表3：错误分析

| 错误类型 | RoBERTa | Zero-shot | Few-shot | LoRA |
|---------|---------|-----------|----------|------|
| 幻觉 (Hallucination) | `?` | `?` | `?` | `?` |
| 遗漏 (Miss) | `?` | `?` | `?` | `?` |
| 类型混淆 | `?` | `?` | `?` | `?` |
| 边界错误 | `?` | `?` | `?` | `?` |

## 如何更新

当实验完成后，运行：
```bash
# 查看 RoBERTa 结果
cat results/roberta/roberta.json

# 查看 Zero-shot 结果
cat results/zero_shot.json

# 查看 Few-shot 结果
cat results/few_shot_k*.json

# 查看 LoRA 结果
cat results/lora_eval.json
```

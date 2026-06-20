"""
统一评估指标
=============================================
所有实验方法（RoBERTa / Zero-shot / Few-shot / LoRA）
都使用本模块的 compute_f1 进行统一评估。
=============================================
"""

import json
import re
from typing import List, Dict, Tuple, Set


# ==============================
# CLUENER 标签定义（全局统一）
# ==============================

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

# 中文类型映射
TYPE_ZH = {
    "name": "人名", "company": "公司", "address": "地址",
    "game": "游戏", "government": "政府", "movie": "电影",
    "organization": "组织", "position": "职位", "scene": "场景",
}


# ==============================
# 实体归一化
# ==============================

def normalize(pred: List[Dict]) -> Set[Tuple[str, str]]:
    """将实体列表转为 (entity, type) 集合，用于 F1 计算。"""
    result = set()
    for e in pred:
        if isinstance(e, dict) and "entity" in e and "type" in e:
            result.add((e["entity"].strip(), e["type"].strip()))
    return result


# ==============================
# F1 计算（核心）
# ==============================

def compute_f1(
    preds: List[List[Dict]],
    golds: List[List[Dict]],
) -> Dict[str, float]:
    """
    统一实体级 F1 计算。

    Args:
        preds: [[{"entity":"...", "type":"..."}, ...], ...]
        golds: 同上，标准答案

    Returns:
        {"precision": float, "recall": float, "f1": float}
    """
    tp, fp, fn = 0, 0, 0

    for p, g in zip(preds, golds):
        p_set = normalize(p)
        g_set = normalize(g)

        tp += len(p_set & g_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_f1_per_type(
    preds: List[List[Dict]],
    golds: List[List[Dict]],
) -> Dict[str, Dict[str, float]]:
    """按实体类型分别计算 F1。"""
    # 收集所有类型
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


# ==============================
# JSON 合法性检查
# ==============================

def check_json_validity(text: str) -> bool:
    """检查 LLM 输出是否为合法 JSON。"""
    json_str = extract_json(text)
    if json_str is None:
        return False
    try:
        json.loads(json_str)
        return True
    except json.JSONDecodeError:
        return False


def extract_json(text: str) -> str | None:
    """从 LLM 回复中提取 JSON 字符串。"""
    if not text:
        return None

    # 尝试 Markdown 代码块
    m = re.search(r'```(?:json)?\s*\n?(\[.*?\])\n?\s*```', text, re.DOTALL)
    if m:
        return m.group(1)

    # 尝试纯 JSON 数组
    m = re.search(r'(\[.*?\])', text, re.DOTALL)
    if m:
        return m.group(1)

    return None


def parse_llm_response(text: str) -> List[Dict]:
    """从 LLM 回复解析实体列表。"""
    json_str = extract_json(text)
    if json_str is None:
        return []

    try:
        entities = json.loads(json_str)
        if isinstance(entities, list):
            return [
                {"entity": str(e["entity"]), "type": str(e["type"])}
                for e in entities
                if isinstance(e, dict) and "entity" in e and "type" in e
            ]
    except json.JSONDecodeError:
        pass

    return []


# ==============================
# 错误分析
# ==============================

def error_analysis(
    preds: List[List[Dict]],
    golds: List[List[Dict]],
) -> Dict:
    """
    自动错误分析:
      - boundary_error: 边界识别错误
      - type_confusion: 类型混淆
      - hallucination: 幻觉（预测了不存在的实体）
      - miss: 遗漏（未预测出实体）
    """
    total_hallucination = 0
    total_miss = 0
    type_confusions = []
    boundary_errors = []

    for p, g in zip(preds, golds):
        p_set = normalize(p)
        g_set = normalize(g)

        total_hallucination += len(p_set - g_set)
        total_miss += len(g_set - p_set)

        # 类型混淆：边界对但类型错
        p_by_entity = {e["entity"]: e["type"] for e in p}
        g_by_entity = {e["entity"]: e["type"] for e in g}
        for ent in set(p_by_entity) & set(g_by_entity):
            if p_by_entity[ent] != g_by_entity[ent]:
                type_confusions.append({
                    "entity": ent,
                    "gold": g_by_entity[ent],
                    "pred": p_by_entity[ent],
                })

        # 边界错误：类型对但边界偏
        g_by_type = {}
        for e in g:
            g_by_type.setdefault(e["type"], []).append(e["entity"])
        for e in p:
            if e["type"] in g_by_type:
                for ge in g_by_type[e["type"]]:
                    if e["entity"] != ge and (
                        e["entity"] in ge or ge in e["entity"]
                    ):
                        boundary_errors.append({
                            "pred": e["entity"],
                            "gold": ge,
                            "type": e["type"],
                        })

    return {
        "hallucination": total_hallucination,
        "miss": total_miss,
        "type_confusion_count": len(type_confusions),
        "boundary_error_count": len(boundary_errors),
        "type_confusion_examples": type_confusions[:10],
        "boundary_error_examples": boundary_errors[:10],
    }

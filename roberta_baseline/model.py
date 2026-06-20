"""
RoBERTa NER 模型
=============================================
使用 hfl/chinese-roberta-wwm-ext + TokenClassification 头。
=============================================
"""

from transformers import AutoModelForTokenClassification

from roberta_baseline.dataset import label_list, label2id, id2label, num_labels


def create_model(model_name: str = "hfl/chinese-roberta-wwm-ext"):
    """
    创建 RoBERTa Token Classification 模型。
    
    Returns:
        model: BertForTokenClassification
    """
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    return model


if __name__ == "__main__":
    model = create_model()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数: {total:,}")
    print(f"可训练参数: {trainable:,}")
    print(f"模型: {model.config._name_or_path}")

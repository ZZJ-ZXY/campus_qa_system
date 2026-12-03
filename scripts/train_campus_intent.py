from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import Dataset
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
    Trainer,
    TrainingArguments,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DATA_DIR = PROJECT_ROOT / "data" / "intent"
SOURCE_MODEL_DIR = Path(
    r"D:\APP\Model\bert_query_classifier"
)
TARGET_MODEL_DIR = Path(
    r"D:\APP\Model\bert_campus_intent"
)
OUTPUT_DIR = PROJECT_ROOT / "training_output" / "campus_intent"


class IntentDataset(Dataset):
    """直接读取JSONL，避免datasets与NumPy2的兼容问题。"""

    def __init__(
        self,
        file_path: Path,
        tokenizer: BertTokenizer,
        max_length: int = 64,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        with file_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            for line in file:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        encoded = self.tokenizer(
            sample["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": (
                encoded["attention_mask"].squeeze(0)
            ),
            "token_type_ids": (
                encoded["token_type_ids"].squeeze(0)
            ),
            "labels": torch.tensor(
                sample["label"],
                dtype=torch.long,
            ),
        }


def compute_metrics(eval_prediction) -> dict:
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )
    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def main() -> None:
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"意图数据目录不存在：{DATA_DIR}"
        )

    if not SOURCE_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"基础模型不存在：{SOURCE_MODEL_DIR}"
        )

    tokenizer = BertTokenizer.from_pretrained(
        str(SOURCE_MODEL_DIR)
    )
    model = BertForSequenceClassification.from_pretrained(
        str(SOURCE_MODEL_DIR),
        num_labels=2,
        id2label={
            0: "非专业咨询",
            1: "专业咨询",
        },
        label2id={
            "非专业咨询": 0,
            "专业咨询": 1,
        },
    )

    # 冻结嵌入层和前8层，训练最后4层、Pooler和分类头。
    for parameter in model.bert.embeddings.parameters():
        parameter.requires_grad = False

    for layer in model.bert.encoder.layer[:8]:
        for parameter in layer.parameters():
            parameter.requires_grad = False

    train_dataset = IntentDataset(
        DATA_DIR / "train.jsonl",
        tokenizer,
    )
    validation_dataset = IntentDataset(
        DATA_DIR / "eval.jsonl",
        tokenizer,
    )
    print(
        f"训练样本={len(train_dataset)}，"
        f"验证样本={len(validation_dataset)}"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_arguments = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=4,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=20,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        seed=42,
        dataloader_num_workers=0,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("开始训练校园意图分类模型")
    trainer.train()

    prediction_output = trainer.predict(
        validation_dataset
    )
    metrics = compute_metrics(
        (
            prediction_output.predictions,
            prediction_output.label_ids,
        )
    )
    predictions = np.argmax(
        prediction_output.predictions,
        axis=-1,
    )
    matrix = confusion_matrix(
        prediction_output.label_ids,
        predictions,
        labels=[0, 1],
    )

    TARGET_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    trainer.save_model(str(TARGET_MODEL_DIR))
    tokenizer.save_pretrained(str(TARGET_MODEL_DIR))

    metrics_payload = {
        **metrics,
        "confusion_matrix": matrix.tolist(),
        "label_mapping": {
            "0": "非专业咨询",
            "1": "专业咨询",
        },
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
    }
    metrics_path = TARGET_MODEL_DIR / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            metrics_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 70)
    print("训练完成")
    print(f"模型目录：{TARGET_MODEL_DIR}")
    print(json.dumps(metrics_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import torch
from transformers import (
    BertForSequenceClassification,
    BertTokenizer,
)

from base.config import config
from base.logger import logger


GENERAL_INTENT = "非专业咨询"
PROFESSIONAL_INTENT = "专业咨询"


class QueryClassifier:
    """使用本地微调BERT识别通用与校园专业问题。"""

    def __init__(
        self,
        model_dir: str | Path | None = None,
    ) -> None:
        model_path = (
            Path(model_dir)
            if model_dir
            else Path(config.BERT_QUERY_CLASSIFIER_DIR)
        )

        try:
            self.tokenizer = BertTokenizer.from_pretrained(
                model_path
            )
            self.model = (
                BertForSequenceClassification
                .from_pretrained(model_path)
                .eval()
            )
        except Exception:
            logger.exception(
                "意图识别模型加载失败：%s",
                model_path,
            )
            raise

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        logger.info(
            "意图识别模型加载完成：%s，device=%s",
            model_path,
            self.device,
        )

    def predict_intent(self, query: str) -> dict[str, object]:
        """预测问题意图和分类置信度。"""
        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("用户问题不能为空")

        encodings = self.tokenizer(
            cleaned_query,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        )
        encodings = {
            name: tensor.to(self.device)
            for name, tensor in encodings.items()
        }

        with torch.inference_mode():
            logits = self.model(**encodings).logits
            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0]
            confidence, prediction = torch.max(
                probabilities,
                dim=0,
            )

        label = (
            PROFESSIONAL_INTENT
            if int(prediction.item()) == 1
            else GENERAL_INTENT
        )
        result = {
            "intent": label,
            "confidence": float(confidence.item()),
        }

        logger.info(
            "意图识别完成：intent=%s, confidence=%.4f, query=%s",
            result["intent"],
            result["confidence"],
            cleaned_query,
        )
        return result

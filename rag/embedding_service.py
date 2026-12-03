from __future__ import annotations

from milvus_model.hybrid import BGEM3EmbeddingFunction

from base.config import config
from base.logger import logger


class EmbeddingService:
    """使用本地BGE-M3生成稠密和稀疏向量。"""

    def __init__(self) -> None:
        model_path = config.BGE_M3_DIR

        try:
            self.embedding = BGEM3EmbeddingFunction(
                model_name_or_path=model_path,
                use_fp16=False,
            )
        except Exception:
            logger.exception(
                "BGE-M3模型加载失败：%s",
                model_path,
            )
            raise

        self.dense_dimension = int(
            self.embedding.dim["dense"]
        )

        logger.info(
            "BGE-M3模型加载完成，稠密向量维度=%d",
            self.dense_dimension,
        )

    def embed_texts(
        self,
        texts: list[str],
    ) -> dict[str, object]:
        """批量生成文本的稠密向量和稀疏向量。"""
        cleaned_texts: list[str] = []

        for index, text in enumerate(texts, start=1):
            if not isinstance(text, str):
                raise TypeError(
                    f"第{index}个文本不是字符串"
                )

            cleaned_text = text.strip()

            if not cleaned_text:
                raise ValueError(
                    f"第{index}个文本内容为空"
                )

            cleaned_texts.append(cleaned_text)

        if not cleaned_texts:
            raise ValueError("没有可向量化的文本")

        try:
            embeddings = self.embedding(cleaned_texts)
        except Exception:
            logger.exception(
                "BGE-M3向量生成失败，文本数量=%d",
                len(cleaned_texts),
            )
            raise

        dense_vectors = embeddings.get("dense")
        sparse_vectors = embeddings.get("sparse")

        if dense_vectors is None or sparse_vectors is None:
            raise ValueError(
                "BGE-M3输出缺少dense或sparse向量"
            )

        if len(dense_vectors) != len(cleaned_texts):
            raise ValueError(
                "稠密向量数量与文本数量不一致"
            )

        logger.info(
            "BGE-M3向量生成完成，文本数量=%d",
            len(cleaned_texts),
        )

        return embeddings
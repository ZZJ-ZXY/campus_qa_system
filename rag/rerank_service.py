from __future__ import annotations

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from base.config import config
from base.logger import logger


class RerankService:
    """使用本地BGE-Reranker对候选父块重新排序。"""

    def __init__(self) -> None:
        model_path = config.BGE_RERANKER_DIR

        try:
            self.model = CrossEncoder(model_path)
        except Exception:
            logger.exception(
                "BGE-Reranker模型加载失败：%s",
                model_path,
            )
            raise

        logger.info(
            "BGE-Reranker模型加载完成：%s",
            model_path,
        )

    def rerank_documents(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
    ) -> list[Document]:
        """根据用户问题和父块正文重新排序。"""

        cleaned_query = query.strip()

        if not cleaned_query:
            raise ValueError("重排序问题不能为空")

        if not documents:
            return []

        actual_top_k = (
            top_k
            if top_k is not None
            else config.CANDIDATE_M
        )

        if actual_top_k <= 0:
            raise ValueError("重排序保留数量必须大于0")

        pairs = [
            [cleaned_query, document.page_content]
            for document in documents
        ]

        try:
            scores = self.model.predict(pairs)
        except Exception:
            logger.exception(
                "BGE-Reranker打分失败，候选数量=%d",
                len(documents),
            )
            raise

        if len(scores) != len(documents):
            raise ValueError(
                "重排序分数数量与文档数量不一致"
            )

        ranked_pairs = sorted(
            zip(scores, documents),
            key=lambda item: float(item[0]),
            reverse=True,
        )

        reranked_documents: list[Document] = []

        for score, document in ranked_pairs[:actual_top_k]:
            metadata = dict(document.metadata)
            metadata["rerank_score"] = float(score)

            reranked_documents.append(
                Document(
                    page_content=document.page_content,
                    metadata=metadata,
                )
            )

        logger.info(
            "BGE-Reranker重排序完成：候选=%d，保留=%d",
            len(documents),
            len(reranked_documents),
        )
        return reranked_documents
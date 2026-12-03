from __future__ import annotations

from langchain_core.documents import Document

from base.logger import logger


def convert_hits_to_parent_documents(
    hits: list,
) -> list[Document]:
    """把Milvus子块命中结果转换为去重后的父块文档。"""
    parent_documents: dict[str, Document] = {}

    for hit in hits:
        entity = hit.get("entity", {})
        parent_id = entity.get("parent_id")
        parent_content = entity.get("parent_content")

        if not parent_id or not parent_content:
            logger.warning(
                "跳过缺少parent_id或parent_content的检索结果"
            )
            continue

        retrieval_score = float(
            hit.get("distance", 0.0)
        )

        existing_document = parent_documents.get(
            parent_id
        )

        if existing_document is None:
            parent_documents[parent_id] = Document(
                page_content=str(parent_content),
                metadata={
                    "parent_id": str(parent_id),
                    "source": entity.get("source", "unknown"),
                    "file_name": entity.get(
                        "file_name",
                        "unknown",
                    ),
                    "timestamp": entity.get(
                        "timestamp",
                        "",
                    ),
                    "retrieval_score": retrieval_score,
                },
            )
            continue

        old_score = float(
            existing_document.metadata.get(
                "retrieval_score",
                0.0,
            )
        )

        if retrieval_score > old_score:
            existing_document.metadata[
                "retrieval_score"
            ] = retrieval_score

    result = list(parent_documents.values())

    logger.info(
        "子块转父块完成：原始hits=%d，父块=%d",
        len(hits),
        len(result),
    )
    return result
from __future__ import annotations

from langchain_core.documents import Document

from base.logger import logger


def build_rag_context(
    parent_documents: list[Document],
) -> str:
    """把重排序后的父块整理为大模型上下文。"""
    context_parts: list[str] = []

    for index, document in enumerate(
        parent_documents,
        start=1,
    ):
        content = document.page_content.strip()

        if not content:
            logger.warning(
                "跳过空父块：序号=%d",
                index,
            )
            continue

        context_parts.append(
            "\n".join(
                [
                    f"[参考资料{index}]",
                    content,
                ]
            )
        )

    if not context_parts:
        logger.warning("没有可用于构建上下文的文档")
        return ""

    context = "\n\n".join(context_parts)
    logger.info(
        "RAG上下文构建完成：父块数量=%d，字符数=%d",
        len(context_parts),
        len(context),
    )
    return context

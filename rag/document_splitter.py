from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from base.config import config
from base.logger import logger


def split_documents_into_parent_child(
    #接收上一步加载得到的完整文档列表。
    documents: list[Document],
    parent_chunk_size: int | None = None,
    child_chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """把整篇文档切分为父子块，并返回全部子块。"""
    actual_parent_size = (
        parent_chunk_size
        if parent_chunk_size is not None
        else config.PARENT_CHUNK_SIZE
    )
    actual_child_size = (
        child_chunk_size
        if child_chunk_size is not None
        else config.CHILD_CHUNK_SIZE
    )
    actual_overlap = (
        chunk_overlap
        if chunk_overlap is not None
        else config.CHUNK_OVERLAP
    )

    if actual_parent_size <= 0:
        raise ValueError("父块大小必须大于0")

    if actual_child_size <= 0:
        raise ValueError("子块大小必须大于0")

    if actual_child_size > actual_parent_size:
        raise ValueError(
            "子块大小不能大于父块大小"
        )

    separators = [
        "\n\n",
        "\n",
        "。",
        "！",
        "？",
        "；",
        "，",
        " ",
        "",
    ]

    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=actual_parent_size,
        chunk_overlap=actual_overlap,
        separators=separators,
        keep_separator=True,
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=actual_child_size,
        chunk_overlap=actual_overlap,
        separators=separators,
        keep_separator=True,
    )

    child_documents: list[Document] = []

    for document_index, document in enumerate(
        documents,
        start=1,
    ):
        parent_documents = parent_splitter.split_documents(
            [document]
        )

        for parent_index, parent_document in enumerate(
            parent_documents,
            start=1,
        ):
            parent_content = (
                parent_document.page_content.strip()
            )

            if not parent_content:
                continue

            parent_metadata = dict(
                parent_document.metadata
            )
            parent_id_source = (
                f"{document_index}|"
                f"{parent_index}|"
                f"{parent_metadata.get('file_path', '')}|"
                f"{parent_content}"
            )
            parent_id = hashlib.sha256(
                parent_id_source.encode("utf-8")
            ).hexdigest()[:20]

            child_documents_for_parent = (
                child_splitter.split_documents(
                    [parent_document]
                )
            )

            for child_index, child_document in enumerate(
                child_documents_for_parent,
                start=1,
            ):
                child_content = (
                    child_document.page_content.strip()
                )

                if not child_content:
                    continue

                child_id_source = (
                    f"{parent_id}|"
                    f"{child_index}|"
                    f"{child_content}"
                )
                child_id = hashlib.sha256(
                    child_id_source.encode("utf-8")
                ).hexdigest()[:20]

                metadata = dict(
                    child_document.metadata
                )
                metadata.update(
                    {
                        "parent_id": parent_id,
                        "parent_content": parent_content,
                        "child_id": child_id,
                        "document_index": document_index,
                        "parent_index": parent_index,
                        "child_index": child_index,
                    }
                )

                child_documents.append(
                    Document(
                        page_content=child_content,
                        metadata=metadata,
                    )
                )

        logger.info(
            "文档切块完成：file=%s，父块=%d",
            document.metadata.get("file_name", ""),
            len(parent_documents),
        )

    logger.info(
        "父子切块完成：原始文档=%d，子块总数=%d",
        len(documents),
        len(child_documents),
    )
    return child_documents
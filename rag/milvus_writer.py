from __future__ import annotations

from langchain_core.documents import Document


def build_milvus_record(
    document: Document,
    dense_vector: object,
    sparse_vector: object,
) -> dict:
    """把子块和向量组装成Milvus记录。"""
    metadata = document.metadata
    required_fields = [
        "child_id",
        "parent_id",
        "parent_content",
        "source",
        "file_name",
        "timestamp",
    ]

    for field_name in required_fields:
        if field_name not in metadata:
            raise KeyError(
                f"文档缺少元数据字段：{field_name}"
            )

    sparse_coo = sparse_vector.tocoo()

    sparse_dict = {
        int(index): float(value)
        for index, value in zip(
            sparse_coo.col,
            sparse_coo.data,
        )
    }

    dense_list = [
        float(value)
        for value in dense_vector
    ]

    return {
        "id": metadata["child_id"],
        "text": document.page_content,
        "dense_vector": dense_list,
        "sparse_vector": sparse_dict,
        "parent_id": metadata["parent_id"],
        "parent_content": metadata["parent_content"],
        "source": metadata["source"],
        "file_name": metadata["file_name"],
        "timestamp": metadata["timestamp"],
    }
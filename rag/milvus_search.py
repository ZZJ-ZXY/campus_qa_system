from __future__ import annotations

from pymilvus import (
    AnnSearchRequest,
    MilvusClient,
    WeightedRanker,
)

from base.config import config
from base.logger import logger


def hybrid_search_milvus(
    client: MilvusClient,
    query_embedding: dict[str, object],
    source_filter: str | None = None,
    limit: int | None = None,
    collection_name: str | None = None,
) -> list:
    """使用稠密和稀疏向量执行Milvus混合检索。"""
    target_collection = (
        collection_name
        if collection_name
        else config.MILVUS_COLLECTION_NAME
    )
    actual_limit = (
        limit
        if limit is not None
        else config.RETRIEVAL_K
    )

    if actual_limit <= 0:
        raise ValueError("检索数量必须大于0")

    if (
        source_filter
        and source_filter not in config.VALID_SOURCES
    ):
        raise ValueError(
            f"非法业务分类：{source_filter}"
        )

    dense_vectors = query_embedding.get("dense")
    sparse_vectors = query_embedding.get("sparse")

    if dense_vectors is None or sparse_vectors is None:
        raise ValueError(
            "查询向量缺少dense或sparse结果"
        )

    dense_query = [
        float(value)
        for value in dense_vectors[0]
    ]

    sparse_row = sparse_vectors[0].tocoo()
    sparse_query = {
        int(index): float(value)
        for index, value in zip(
            sparse_row.col,
            sparse_row.data,
        )
    }

    filter_expr = (
        f"source == '{source_filter}'"
        if source_filter
        else ""
    )

    dense_request = AnnSearchRequest(
        data=[dense_query],
        anns_field="dense_vector",
        param={
            "metric_type": "IP",
            "params": {"nprobe": 10},
        },
        limit=actual_limit,
        expr=filter_expr,
    )
    sparse_request = AnnSearchRequest(
        data=[sparse_query],
        anns_field="sparse_vector",
        param={"metric_type": "IP"},
        limit=actual_limit,
        expr=filter_expr,
    )

    ranker = WeightedRanker(0.7, 1.0)

    try:
        search_result = client.hybrid_search(
            collection_name=target_collection,
            reqs=[
                dense_request,
                sparse_request,
            ],
            ranker=ranker,
            limit=actual_limit,
            output_fields=[
                "text",
                "parent_id",
                "parent_content",
                "source",
                "file_name",
                "timestamp",
            ],
        )
    except Exception:
        logger.exception(
            "Milvus混合检索失败：%s",
            target_collection,
        )
        raise

    hits = search_result[0] if search_result else []

    logger.info(
        "Milvus混合检索完成：source=%s, hits=%d",
        source_filter or "全部",
        len(hits),
    )
    return hits
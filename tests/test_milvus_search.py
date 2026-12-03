from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.embedding_service import EmbeddingService
from rag.milvus_client import (
    connect_milvus,
    ensure_milvus_database,
)
from rag.milvus_search import hybrid_search_milvus


def main() -> None:
    query = "宿舍知识库加载测试"
    source_filter = "dorm"

    embedding_service = EmbeddingService()
    query_embedding = embedding_service.embed_texts(
        [query]
    )

    client = connect_milvus()

    try:
        ensure_milvus_database(client)
        hits = hybrid_search_milvus(
            client=client,
            query_embedding=query_embedding,
            source_filter=source_filter,
            limit=3,
        )

        print("=" * 70)
        print("查询问题：", query)
        print("业务分类：", source_filter)
        print("命中数量：", len(hits))

        for index, hit in enumerate(hits, start=1):
            entity = hit["entity"]

            print("=" * 70)
            print("结果序号：", index)
            print("相似度：", hit["distance"])
            print("业务分类：", entity.get("source"))
            print("文件名：", entity.get("file_name"))
            print("子块正文：", entity.get("text"))
            print(
                "父块正文：",
                entity.get("parent_content"),
            )
    finally:
        client.close()
        print("Milvus连接已关闭")


if __name__ == "__main__":
    main()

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
from rag.parent_document import (
    convert_hits_to_parent_documents,
)
from rag.rerank_service import RerankService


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
            limit=10,
        )
        parent_documents = (
            convert_hits_to_parent_documents(hits)
        )

        rerank_service = RerankService()
        reranked_documents = (
            rerank_service.rerank_documents(
                query=query,
                documents=parent_documents,
                top_k=2,
            )
        )

        print("=" * 70)
        print("Milvus hits：", len(hits))
        print("去重父块：", len(parent_documents))
        print("重排后父块：", len(reranked_documents))

        for index, document in enumerate(
            reranked_documents,
            start=1,
        ):
            print("=" * 70)
            print("父块序号：", index)
            print("业务分类：", document.metadata["source"])
            print("文件名：", document.metadata["file_name"])
            print(
                "Milvus分数：",
                document.metadata["retrieval_score"],
            )
            print(
                "Reranker分数：",
                document.metadata["rerank_score"],
            )
            print("父块内容：")
            print(document.page_content)
    finally:
        client.close()
        print("Milvus连接已关闭")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.document_loader import (
    load_documents_from_directory,
)
from base.config import config
from rag.document_splitter import (
    split_documents_into_parent_child,
)
from rag.embedding_service import EmbeddingService
from rag.milvus_writer import build_milvus_record


def main() -> None:
    documents = load_documents_from_directory(
        config.KNOWLEDGE_DIR
    )
    chunks = split_documents_into_parent_child(
        documents
    )

    service = EmbeddingService()
    embeddings = service.embed_texts(
        [chunk.page_content for chunk in chunks]
    )

    dense_vectors = embeddings["dense"]
    sparse_vectors = embeddings["sparse"]

    record = build_milvus_record(
        document=chunks[0],
        dense_vector=dense_vectors[0],
        sparse_vector=sparse_vectors[0],
    )

    print("=" * 60)
    print("Milvus记录字段：", list(record.keys()))
    print("子块ID：", record["id"])
    print("父块ID：", record["parent_id"])
    print("业务分类：", record["source"])
    print("子块长度：", len(record["text"]))
    print(
        "父块长度：",
        len(record["parent_content"]),
    )
    print(
        "稠密向量维度：",
        len(record["dense_vector"]),
    )
    print(
        "稀疏向量非零数量：",
        len(record["sparse_vector"]),
    )


if __name__ == "__main__":
    main()

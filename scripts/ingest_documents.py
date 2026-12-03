from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from base.config import config
from rag.document_loader import (
    load_documents_from_directory,
)
from rag.document_splitter import (
    split_documents_into_parent_child,
)
from rag.embedding_service import EmbeddingService
from rag.milvus_client import (
    connect_milvus,
    ensure_milvus_collection,
    ensure_milvus_database,
    upsert_milvus_records,
)
from rag.milvus_writer import build_milvus_record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="加载文档、切块、向量化并写入Milvus"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config.KNOWLEDGE_DIR,
        help="知识库数据根目录",
    )
    parser.add_argument(
        "--collection",
        default=config.MILVUS_COLLECTION_NAME,
        help="Milvus集合名称",
    )
    args = parser.parse_args()

    documents = load_documents_from_directory(
        args.data_dir
    )
    if not documents:
        raise RuntimeError("没有加载到可入库文档")

    chunks = split_documents_into_parent_child(
        documents
    )
    if not chunks:
        raise RuntimeError("文档切块结果为空")

    embedding_service = EmbeddingService()
    embeddings = embedding_service.embed_texts(
        [chunk.page_content for chunk in chunks]
    )
    dense_vectors = embeddings["dense"]
    sparse_vectors = embeddings["sparse"]

    records = [
        build_milvus_record(
            document=chunk,
            dense_vector=dense_vectors[index],
            sparse_vector=sparse_vectors[index],
        )
        for index, chunk in enumerate(chunks)
    ]

    client = connect_milvus()

    try:
        ensure_milvus_database(client)
        collection_name = ensure_milvus_collection(
            client,
            embedding_dimension=(
                embedding_service.dense_dimension
            ),
            collection_name=args.collection,
        )
        result = upsert_milvus_records(
            client,
            records,
            collection_name,
        )
        stats = client.get_collection_stats(
            collection_name
        )
    finally:
        client.close()

    print("=" * 70)
    print("文档数量：", len(documents))
    print("子块数量：", len(chunks))
    print("Milvus集合：", collection_name)
    print("写入结果：", result)
    print("集合统计：", stats)


if __name__ == "__main__":
    main()

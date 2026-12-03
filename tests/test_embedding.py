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


def main() -> None:
    documents = load_documents_from_directory(
        config.KNOWLEDGE_DIR
    )
    chunks = split_documents_into_parent_child(
        documents
    )

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    service = EmbeddingService()
    embeddings = service.embed_texts(texts)

    dense_vectors = embeddings["dense"]
    sparse_vectors = embeddings["sparse"]

    print("=" * 70)
    print("文本数量：", len(texts))
    print("稠密向量数量：", len(dense_vectors))
    print("稠密向量维度：", len(dense_vectors[0]))
    print("稀疏向量对象类型：", type(sparse_vectors))

    try:
        sparse_count = sparse_vectors.shape[0]
    except AttributeError:
        sparse_count = len(sparse_vectors)

    print("稀疏向量数量：", sparse_count)
    print("稠密向量前5个值：", dense_vectors[0][:5])


if __name__ == "__main__":
    main()

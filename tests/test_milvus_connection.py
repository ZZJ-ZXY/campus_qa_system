from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.milvus_client import (
    connect_milvus,
    ensure_milvus_collection,
    ensure_milvus_database,
)


def main() -> None:
    client = connect_milvus()

    try:
        database_name = ensure_milvus_database(
            client
        )
        collection_name = ensure_milvus_collection(
            client,
            embedding_dimension=1024,
        )

        collections = client.list_collections()

        print("=" * 60)
        print("当前数据库：", database_name)
        print("集合名称：", collection_name)
        print("数据库内集合：", collections)
        print(
            "集合是否存在：",
            client.has_collection(collection_name),
        )
    finally:
        client.close()
        print("Milvus连接已关闭")


if __name__ == "__main__":
    main()

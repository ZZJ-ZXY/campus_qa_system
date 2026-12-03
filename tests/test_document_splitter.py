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


def main() -> None:
    documents = load_documents_from_directory(
        config.KNOWLEDGE_DIR
    )

    child_documents = split_documents_into_parent_child(
        documents
    )

    parent_ids = {
        document.metadata["parent_id"]
        for document in child_documents
    }

    print("=" * 70)
    print("原始文档数量：", len(documents))
    print("父块数量：", len(parent_ids))
    print("子块数量：", len(child_documents))

    for index, document in enumerate(
        child_documents,
        start=1,
    ):
        print("=" * 70)
        print("子块序号：", index)
        print("业务分类：", document.metadata["source"])
        print("文件名：", document.metadata["file_name"])
        print("父块ID：", document.metadata["parent_id"])
        print("子块ID：", document.metadata["child_id"])
        print(
            "父块长度：",
            len(document.metadata["parent_content"]),
        )
        print("子块长度：", len(document.page_content))
        print("子块内容：")
        print(document.page_content)


if __name__ == "__main__":
    main()

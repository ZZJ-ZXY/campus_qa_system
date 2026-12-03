from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.document_loader import (
    load_documents_from_directory,
)
from base.config import config


def main() -> None:
    data_directory = config.KNOWLEDGE_DIR

    documents = load_documents_from_directory(
        data_directory
    )

    print("=" * 70)
    print("加载文档数量：", len(documents))

    if not documents:
        print("没有加载到文档")
        return

    source_counter = Counter(
        document.metadata["source"]
        for document in documents
    )
    extension_counter = Counter(
        Path(
            document.metadata["file_path"]
        ).suffix.lower()
        for document in documents
    )

    print("业务分类统计：", dict(source_counter))
    print("文件类型统计：", dict(extension_counter))

    for index, document in enumerate(
        documents,
        start=1,
    ):
        file_path = Path(
            document.metadata["file_path"]
        )

        print("=" * 70)
        print("文档序号：", index)
        print("业务分类：", document.metadata["source"])
        print("文件名：", document.metadata["file_name"])
        print("文件类型：", file_path.suffix.lower())
        print("文件路径：", file_path)
        print("正文长度：", len(document.page_content))
        print("正文前100字：")
        print(document.page_content[:100])


if __name__ == "__main__":
    main()

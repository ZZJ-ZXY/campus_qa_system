from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.rerank_service import RerankService


def main() -> None:
    service = RerankService()

    print("=" * 60)
    print("重排序模型加载成功")
    print("模型对象类型：", type(service.model))


if __name__ == "__main__":
    main()

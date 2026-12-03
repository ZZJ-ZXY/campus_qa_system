from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.rag_service import RAGService


def main() -> None:
    service = RAGService()

    try:
        result = service.answer(
            query="宿舍设施损坏应该怎么报修？",
            source_filter="dorm",
        )

        print("=" * 70)
        print("回答路由：", result["route"])
        print("意图识别：", result["intent"])
        print(
            "意图置信度：",
            round(float(result["intent_confidence"]), 4),
        )
        print("检索策略：", result["strategy"])
        print("检索问题：")
        for query in result["retrieval_queries"]:
            print("-", query)
        print("引用来源：", result["sources"])
        print("最终回答：")
        print(result["answer"])
    finally:
        service.close()


if __name__ == "__main__":
    main()

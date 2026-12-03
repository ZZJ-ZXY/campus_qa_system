from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.query_classifier import QueryClassifier


def main() -> None:
    classifier = QueryClassifier()
    test_queries = [
        "你好，你是谁？",
        "什么是机器学习？",
        "宿舍怎么报修？",
        "校园卡丢了怎么办？",
        "奖学金申请需要什么条件？",
    ]

    for query in test_queries:
        result = classifier.predict_intent(query)
        print("=" * 60)
        print("问题：", query)
        print("意图：", result["intent"])
        print(
            "置信度：",
            round(float(result["confidence"]), 4),
        )


if __name__ == "__main__":
    main()

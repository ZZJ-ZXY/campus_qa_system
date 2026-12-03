from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qa_system import IntegratedQASystem


def main() -> None:
    service = IntegratedQASystem()

    try:
        test_cases = [
            ("校园智答支持哪些业务分类？", None),
            ("什么是机器学习？", None),
            ("宿舍设施损坏应该怎么报修？", "dorm"),
        ]

        for query, source_filter in test_cases:
            result = service.answer(
                query=query,
                source_filter=source_filter,
            )

            print("=" * 70)
            print("用户问题：", query)
            print("业务分类：", source_filter or "全部")
            print("回答路由：", result["route"])

            if result["route"] == "faq":
                print("FAQ分数：", result["score"])
                print("声明答案来源：", result["source"])
            else:
                print("意图识别：", result["intent"])
                print("检索策略：", result["strategy"])
                print("引用来源：", result["sources"])

            print("最终回答：")
            print(result["answer"])
    finally:
        service.close()


if __name__ == "__main__":
    main()

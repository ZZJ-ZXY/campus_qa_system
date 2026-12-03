from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.query_classifier import QueryClassifier


MODEL_DIR = Path(r"D:\APP\Model\bert_campus_intent")


def main() -> None:
    classifier = QueryClassifier(model_dir=MODEL_DIR)

    test_queries = [
        ("你好", "非专业咨询"),
        ("什么是机器学习？", "非专业咨询"),
        ("解释一下RAG的原理", "非专业咨询"),
        ("Python和Java有什么区别？", "非专业咨询"),
        ("如何提高学习效率？", "非专业咨询"),
        ("学生和同学发生冲突了怎么办？", "专业咨询"),
        ("宿舍停电了找谁？", "专业咨询"),
        ("怎么申请调宿？", "专业咨询"),
        ("校园卡丢了怎么办？", "专业咨询"),
        ("毕业档案应该转到哪里？", "专业咨询"),
        ("一等奖学金需要什么排名？", "专业咨询"),
        ("教务系统密码忘了怎么办？", "专业咨询"),
        ("校园内可以骑电动车吗？", "专业咨询"),
        ("校医院周末上班吗？", "专业咨询"),
    ]

    correct = 0
    for query, expected in test_queries:
        result = classifier.predict_intent(query)
        is_correct = result["intent"] == expected
        correct += int(is_correct)

        print("=" * 70)
        print("问题：", query)
        print("期望：", expected)
        print("预测：", result["intent"])
        print(
            "置信度：",
            round(float(result["confidence"]), 4),
        )
        print("结果：", "正确" if is_correct else "错误")

    print("=" * 70)
    print(
        f"手工测试准确率：{correct}/{len(test_queries)}"
        f" = {correct / len(test_queries):.2%}"
    )


if __name__ == "__main__":
    main()

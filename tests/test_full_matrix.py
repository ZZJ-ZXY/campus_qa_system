from __future__ import annotations

from pathlib import Path
import sys
import time


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qa_system import IntegratedQASystem


TEST_CASES = [
    {
        "query": "你好",
        "source": None,
        "route": "greeting",
    },
    {
        "query": "你是谁？",
        "source": None,
        "route": "greeting",
    },
    {
        "query": "你好，我想问宿舍怎么报修？",
        "source": None,
        "route": {"faq", "professional"},
    },
    {
        "query": "校园卡丢了第一步做什么？",
        "source": "campus_card",
        "route": "faq",
        "faq_source": "campus_card",
    },
    {
        "query": "一等奖学金的排名要求是什么？",
        "source": "scholarship",
        "route": "faq",
        "faq_source": "scholarship",
    },
    {
        "query": "就业协议遗失怎么办？",
        "source": "employment",
        "route": "faq",
        "faq_source": "employment",
    },
    {
        "query": "校医院周末上班吗？",
        "source": "campus_service",
        "route": "faq",
        "faq_source": "campus_service",
    },
    {
        "query": "什么是机器学习？",
        "source": None,
        "route": "general",
    },
    {
        "query": "解释一下RAG的基本原理",
        "source": None,
        "route": "general",
    },
    {
        "query": "宿舍设施损坏应该怎么报修？",
        "source": "dorm",
        "route": "professional",
        "sources_include": "宿舍报修与安全指南.txt",
    },
    {
        "query": "和同学发生冲突了怎么办？",
        "source": "campus_service",
        "route": "professional",
        "sources_include": "学生事务与校园服务指南.txt",
    },
    {
        "query": "肚子疼我应该怎么办啊",
        "source": "campus_service",
        "route": {"faq", "professional"},
        "faq_source": "campus_service",
    },
    {
        "query": "校园卡那个事情现在怎么弄？",
        "source": "campus_card",
        "route": "professional",
        "strategy_in": {"查询扩写"},
        "source_count_min": 1,
    },
    {
        "query": (
            "校园卡补办需要哪些材料，"
            "宿舍报修又需要提供什么信息？"
        ),
        "source": None,
        "route": "professional",
        "strategy_in": {"子查询拆分"},
        "source_count_min": 1,
    },
    {
        "query": (
            "我最近办理很多事情都遇到困难，"
            "现在只想知道宿舍停电后应该找谁处理？"
        ),
        "source": "dorm",
        "route": "professional",
        "strategy_in": {"查询简化", "直接检索"},
        "sources_include": "宿舍报修与安全指南.txt",
    },
    {
        "query": "食堂米饭好吃吗？",
        "source": None,
        "route": "professional",
        "sources_empty": True,
        "answer_contains": "信息不足",
    },
    {
        "query": "宿舍设施损坏怎么报修？",
        "source": "scholarship",
        "route": "professional",
        "sources_empty": True,
        "answer_contains": "信息不足",
    },
]


def validate_case(result: dict, case: dict) -> list[str]:
    errors = []

    expected_routes = (
        set(case["route"])
        if isinstance(case["route"], (set, list, tuple))
        else {case["route"]}
    )
    if result.get("route") not in expected_routes:
        errors.append(
            f"route={result.get('route')}，"
            f"期望{expected_routes}"
        )

    if case.get("faq_source") and result.get("source") != case["faq_source"]:
        errors.append(
            f"FAQ source={result.get('source')}，"
            f"期望{case['faq_source']}"
        )

    if case.get("strategy_in"):
        if result.get("strategy") not in case["strategy_in"]:
            errors.append(
                f"strategy={result.get('strategy')}，"
                f"期望{case['strategy_in']}"
            )

    sources = result.get("sources") or []

    if case.get("sources_include"):
        source_files = {
            source.get("file_name")
            for source in sources
        }
        if case["sources_include"] not in source_files:
            errors.append(
                f"未引用{case['sources_include']}"
            )

    if case.get("source_count_min"):
        if len(sources) < case["source_count_min"]:
            errors.append(
                f"来源数量{len(sources)}少于"
                f"{case['source_count_min']}"
            )

    if case.get("sources_empty") and sources:
        errors.append("预期无来源，但返回了引用文件")

    if case.get("answer_contains"):
        if case["answer_contains"] not in result.get("answer", ""):
            errors.append(
                f"回答未包含“{case['answer_contains']}”"
            )

    return errors


def main() -> None:
    service = IntegratedQASystem()
    passed = 0

    try:
        for index, case in enumerate(
            TEST_CASES,
            start=1,
        ):
            started = time.perf_counter()
            result = service.answer(
                query=case["query"],
                source_filter=case["source"],
            )
            elapsed = time.perf_counter() - started
            errors = validate_case(result, case)

            if errors:
                status = "FAIL"
            else:
                status = "PASS"
                passed += 1

            print("=" * 78)
            print(f"测试{index}：{status}")
            print("问题：", case["query"])
            print("分类：", case["source"] or "全部")
            print("路由：", result.get("route"))
            print("策略：", result.get("strategy"))
            print("来源：", result.get("sources", []))
            print("耗时：", f"{elapsed:.2f}s")
            print("回答：", result.get("answer", "")[:300])

            if errors:
                print("失败原因：")
                for error in errors:
                    print("-", error)
    finally:
        service.close()

    print("=" * 78)
    print(
        f"测试完成：{passed}/{len(TEST_CASES)}通过"
    )

    if passed != len(TEST_CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

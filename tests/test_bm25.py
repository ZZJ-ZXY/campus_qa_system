from __future__ import annotations

from pathlib import Path
import sys


# 保证从 scripts 目录右键运行时，也能导入项目根目录下的 faq 和 base
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faq.bm25_search import BM25Search


def main() -> None:
    searcher = BM25Search()

    try:
        test_cases = [
            {
                "query": "校园智答目前支持哪些业务分类？",
                "source_filter": None,
                "description": "标准问题完全匹配",
            },
            {
                "query": "校园卡相关问题应该选择哪个业务分类？",
                "source_filter": "campus_card",
                "description": "校园卡分类精确匹配",
            },
            {
                "query": "宿舍问题应该如何描述？",
                "source_filter": "dorm",
                "description": "宿舍分类精确匹配",
            },
            {
                "query": "校园智答支持哪些业务分类？",
                "source_filter": None,
                "description": "去掉“目前”的近似问题",
            },
            {
                "query": "食堂今天中午吃什么？",
                "source_filter": None,
                "description": "无关联问题，应进入RAG",
            },
        ]

        for index, case in enumerate(test_cases, start=1):
            result = searcher.search(
                query=case["query"],
                source_filter=case["source_filter"],
            )

            print("=" * 70)
            print(f"测试 {index}：{case['description']}")
            print("用户问题：", case["query"])
            print("分类过滤：", case["source_filter"] or "全部")
            print("候选问题：", result["candidate_question"])
            print("匹配来源：", result["source"])
            print("匹配分数：", result["score"])
            print("是否命中FAQ：", result["matched"])
            print("是否进入RAG：", result["need_rag"])

            if result["matched"]:
                print("FAQ答案：", result["answer"])
            else:
                print("FAQ答案：无，交给RAG处理")
    finally:
        searcher.close()


if __name__ == "__main__":
    main()

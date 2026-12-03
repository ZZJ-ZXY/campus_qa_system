from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.llm_factory import create_chat_model
from rag.strategy_selector import StrategySelector


def main() -> None:
    llm = create_chat_model(temperature=0.0)
    selector = StrategySelector(llm)

    test_queries = [
        "宿舍怎么报修？",
        "校园卡和宿舍相关业务分别应该在哪里办理？",
        "我在办理很多手续的时候遇到了各种困难，现在想知道宿舍报修到底应该怎么操作？",
        "奖学金一般有哪些类型？",
    ]

    for query in test_queries:
        strategy = selector.select_strategy(query)
        retrieval_queries = (
            selector.build_retrieval_queries(
                query=query,
                strategy=strategy,
            )
        )

        print("=" * 70)
        print("原问题：", query)
        print("选择策略：", strategy)
        print("检索问题：")
        for retrieval_query in retrieval_queries:
            print("-", retrieval_query)


if __name__ == "__main__":
    main()

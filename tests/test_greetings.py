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
        test_queries = [
            "你好",
            "嗨",
            "您好呀",
            "你是谁？",
            "你叫什么",
            "在吗",
            "谢谢你！",
            "再见",
            "你好，我想问宿舍怎么报修？",
        ]

        for query in test_queries:
            greeting = service.match_greeting(query)
            print("=" * 60)
            print("输入：", query)
            print("是否问候拦截：", greeting is not None)
            print("拦截回答：", greeting)
    finally:
        service.close()


if __name__ == "__main__":
    main()

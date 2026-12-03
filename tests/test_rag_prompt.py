from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.prompt_builder import build_rag_prompt


def main() -> None:
    query = "宿舍知识库加载测试"
    context = """
[参考资料1]
业务分类：dorm
来源文件：loader_test.txt
相关性分数：0.999
正文：
宿舍知识库加载测试。
本文件用于验证宿舍业务文档加载。
""".strip()

    prompt = build_rag_prompt(
        query=query,
        context=context,
    )

    print("=" * 70)
    print("Prompt字符数：", len(prompt))
    print("完整Prompt：")
    print(prompt)


if __name__ == "__main__":
    main()

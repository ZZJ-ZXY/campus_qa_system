from __future__ import annotations

from pathlib import Path
import sys


# 保证右键运行时也能从项目根目录导入 faq 和 base
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from faq.preprocess import normalize_question, tokenize


def main() -> None:
    test_cases = [
        " 校园卡怎么补办？！ ",
        " JAVA 怎么 安装？ ",
        "宿舍问题应该如何描述？",
        "？？？",
        "",
        None,
    ]

    for index, text in enumerate(test_cases, start=1):
        normalized = normalize_question(text)
        tokens = tokenize(text)

        print("=" * 60)
        print(f"测试用例 {index}")
        print("原始输入：", repr(text))
        print("标准化后：", repr(normalized))
        print("分词结果：", tokens)


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path
import random


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "intent"

GENERAL_QUERIES = [
    "你好",
    "嗨",
    "您好",
    "你是谁",
    "你叫什么名字",
    "在吗",
    "谢谢",
    "再见",
    "什么是机器学习",
    "解释一下人工智能",
    "RAG是什么意思",
    "什么是大语言模型",
    "Python和Java有什么区别",
    "如何学习编程",
    "什么是数据库索引",
    "TCP和UDP有什么区别",
    "解释一下HTTP协议",
    "什么是操作系统",
    "计算机网络如何分层",
    "什么是面向对象编程",
    "怎样提高学习效率",
    "如何准备技术面试",
    "帮我制定学习计划",
    "推荐一些编程书籍",
    "如何理解递归",
    "什么是时间复杂度",
    "什么是过拟合",
    "监督学习和无监督学习有什么区别",
    "Transformer的基本结构是什么",
    "向量数据库有什么作用",
    "如何写一份项目总结",
    "帮我解释一段代码",
    "怎么安装Python",
    "如何调试程序",
    "什么是Git分支",
    "怎样使用Docker",
    "什么是REST API",
    "前端和后端有什么区别",
    "如何保护个人密码",
    "什么是大数据",
    "云计算是什么意思",
    "怎样提高简历质量",
    "如何准备自我介绍",
    "帮我翻译一段英文",
    "写一句学习格言",
    "什么是概率",
    "解释一下线性代数中的矩阵",
    "今天适合学习什么",
    "心情不好怎么办",
    "给我讲个笑话",
    "如何保持专注",
]

PROFESSIONAL_QUERIES = [
    "选课什么时候开始",
    "补退选什么时候结束",
    "退课截止时间是什么时候",
    "每学期建议修多少学分",
    "重修课程怎么报名",
    "补考一般什么时候",
    "毕业最低需要多少学分",
    "本科生最长学习年限是多少",
    "转专业什么时候申请",
    "转专业成绩占比是多少",
    "缓考应该怎么办理",
    "成绩有异议怎么复核",
    "一等奖学金需要什么排名",
    "申请奖学金需要哪些条件",
    "奖学金综合成绩怎么计算",
    "奖学金各等级金额是多少",
    "申请奖学金需要哪些材料",
    "困难认定分哪些等级",
    "助学金申请需要什么材料",
    "助学金可以代领吗",
    "勤工助学岗位怎么申请",
    "对奖学金结果有异议怎么办",
    "国家奖学金成绩有什么要求",
    "助学金通过什么方式发放",
    "就业协议怎么办理",
    "就业协议丢了怎么办",
    "毕业生档案要去哪里",
    "档案可以自己长期保管吗",
    "三方协议什么时候签",
    "办理就业手续要收费吗",
    "就业推荐表怎么办理",
    "校园招聘会在哪里查看",
    "学校能帮忙修改简历吗",
    "遇到就业收费诈骗怎么办",
    "签劳动合同要注意什么",
    "毕业离校需要办哪些手续",
    "宿舍设施损坏怎么报修",
    "宿舍停电了怎么办",
    "宿舍漏水找谁处理",
    "怎么申请调宿",
    "退宿需要办理什么",
    "宿舍来访人员可以留宿吗",
    "宿舍能用热得快吗",
    "晚归宿舍怎么报备",
    "和室友发生矛盾怎么办",
    "宿舍有哪些安全规定",
    "门禁卡可以借给别人吗",
    "在哪里查询宿舍报修进度",
    "校园卡丢了怎么办",
    "校园卡怎么挂失",
    "校园卡怎么补办",
    "补办校园卡需要什么材料",
    "补卡一般需要多久",
    "补办校园卡的工本费是多少",
    "校园卡怎么在线充值",
    "充值没有到账怎么办",
    "校园卡余额怎么查询",
    "校园卡可以借给别人用吗",
    "毕业时校园卡怎么退款",
    "捡到别人的校园卡怎么办",
]

PREFIXES_GENERAL = ["", "请问", "我想知道", "麻烦解释一下"]
PREFIXES_PROFESSIONAL = ["", "请问", "我想咨询", "麻烦问一下"]
NO_PREFIX_TEXTS = {
    "你好",
    "嗨",
    "您好",
    "你是谁",
    "你叫什么名字",
    "在吗",
    "谢谢",
    "再见",
}


def expand_queries(
    queries: list[str],
    prefixes: list[str],
    label: int,
) -> list[dict]:
    rows = []
    seen = set()

    for query in queries:
        query_prefixes = (
            [""]
            if query in NO_PREFIX_TEXTS
            else prefixes
        )

        for prefix in query_prefixes:
            text = f"{prefix}{query}".strip()

            if text in seen:
                continue

            seen.add(text)
            rows.append(
                {
                    "text": text,
                    "label": label,
                }
            )

    return rows


def split_rows(
    rows: list[dict],
    eval_ratio: float = 0.2,
) -> tuple[list[dict], list[dict]]:
    train_rows = []
    eval_rows = []

    for label in (0, 1):
        label_rows = [
            row for row in rows if row["label"] == label
        ]
        random.Random(42 + label).shuffle(label_rows)
        eval_size = int(len(label_rows) * eval_ratio)
        eval_rows.extend(label_rows[:eval_size])
        train_rows.extend(label_rows[eval_size:])

    random.Random(2026).shuffle(train_rows)
    random.Random(2027).shuffle(eval_rows)
    return train_rows, eval_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = (
        expand_queries(
            GENERAL_QUERIES,
            PREFIXES_GENERAL,
            0,
        )
        + expand_queries(
            PROFESSIONAL_QUERIES,
            PREFIXES_PROFESSIONAL,
            1,
        )
    )
    train_rows, eval_rows = split_rows(rows)

    write_jsonl(OUTPUT_DIR / "train.jsonl", train_rows)
    write_jsonl(OUTPUT_DIR / "eval.jsonl", eval_rows)

    print(
        f"意图数据生成完成：总数={len(rows)}，"
        f"训练={len(train_rows)}，评估={len(eval_rows)}"
    )


if __name__ == "__main__":
    main()

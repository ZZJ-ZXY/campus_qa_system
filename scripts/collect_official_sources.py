from __future__ import annotations

from pathlib import Path
import re

import requests
from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "rag" / "data"

SOURCES = [
    {
        "category": "academic",
        "file_name": "普通全日制学生学籍管理办法（修订）.txt",
        "url": "https://jwc.hebuet.edu.cn/info/1463/11033.htm",
    },
    {
        "category": "academic",
        "file_name": "学生转专业实施细则.txt",
        "url": "https://jwc.hebuet.edu.cn/info/1463/8623.htm",
    },
    {
        "category": "academic",
        "file_name": "课表编排与运行管理办法.txt",
        "url": "https://jwc.hebuet.edu.cn/info/1038/6903.htm",
    },
    {
        "category": "academic",
        "file_name": "2026-2027学年第一学期期末考试工作安排.txt",
        "url": "https://jwc.hebuet.edu.cn/info/1042/12833.htm",
    },
    {
        "category": "scholarship",
        "file_name": "国家奖助学金评审管理办法_校学字2024第46号.txt",
        "url": "https://student.hebuet.edu.cn/info/1069/44883.htm",
    },
    {
        "category": "scholarship",
        "file_name": "校级学业奖学金励志奖学金评审办法_校学字2024第58号.txt",
        "url": "https://student.hebuet.edu.cn/info/1069/44873.htm",
    },
    {
        "category": "dorm",
        "file_name": "宿舍文明公约.txt",
        "url": "https://student.hebuet.edu.cn/info/1049/44833.htm",
    },
]


def extract_source(source: dict) -> tuple[str, str]:
    response = requests.get(
        source["url"],
        timeout=30,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (compatible; CampusQA/1.0)"
            )
        },
    )
    response.raise_for_status()
    response.encoding = response.apparent_encoding
    soup = BeautifulSoup(response.text, "html.parser")

    title_element = soup.find("h1") or soup.find("h2")
    title = (
        " ".join(title_element.get_text(" ", strip=True).split())
        if title_element
        else source["file_name"].removesuffix(".txt")
    )

    content_element = soup.select_one(".v_news_content")
    if content_element is None:
        content_element = soup.select_one(".content-con")

    if content_element is None:
        raise ValueError(
            f"未找到文章正文：{source['url']}"
        )

    paragraphs = []
    for element in content_element.find_all(
        ["p", "li", "h1", "h2", "h3", "h4", "tr"]
    ):
        text = " ".join(
            element.get_text(" ", strip=True).split()
        )
        if text and text not in paragraphs:
            paragraphs.append(text)

    body = "\n".join(paragraphs).strip()
    if len(body) < 200:
        raise ValueError(
            f"正文过短，可能主要为图片：{source['url']}"
        )

    page_text = soup.get_text("\n", strip=True)
    date_match = re.search(
        r"发布日期[：:]\s*(\d{4}-\d{2}-\d{2})",
        page_text,
    )
    publish_date = date_match.group(1) if date_match else "未知"

    rendered = "\n".join(
        [
            f"标题：{title}",
            f"发布日期：{publish_date}",
            f"官方来源：{source['url']}",
            "说明：本文正文转载自河北工程技术学院官方公开页面。",
            "",
            body,
            "",
        ]
    )
    return title, rendered


def main() -> None:
    for source in SOURCES:
        target_directory = (
            DATA_ROOT / f"{source['category']}_data"
        )
        target_directory.mkdir(
            parents=True,
            exist_ok=True,
        )
        target_path = target_directory / source["file_name"]

        try:
            _, content = extract_source(source)
        except Exception as error:
            print(f"失败：{source['url']} | {error}")
            continue

        target_path.write_text(content, encoding="utf-8")
        print(
            f"成功：{target_path.relative_to(PROJECT_ROOT)}"
            f" | {len(content)}字符"
        )


if __name__ == "__main__":
    main()

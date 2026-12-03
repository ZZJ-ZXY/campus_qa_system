from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app import app


def main() -> None:
    with TestClient(app) as client:
        page_response = client.get("/")
        print("首页：", page_response.status_code)
        print(
            "首页包含校园智答：",
            "校园智答" in page_response.text,
        )

        health_response = client.get("/health")
        print("健康检查：", health_response.status_code)
        print(health_response.json())

        sources_response = client.get("/api/sources")
        print("业务分类：", sources_response.json())

        test_cases = [
            {
                "query": "校园智答支持哪些业务分类？",
                "source_filter": None,
            },
            {
                "query": "宿舍设施损坏应该怎么报修？",
                "source_filter": "dorm",
            },
        ]

        for payload in test_cases:
            print("=" * 70)
            print("请求参数：", payload)
            response = client.post(
                "/api/chat",
                json=payload,
            )
            print("HTTP状态：", response.status_code)
            print("响应内容：")
            print(response.json())


if __name__ == "__main__":
    main()

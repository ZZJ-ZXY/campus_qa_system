from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app import app


def run_stream_case(
    client: TestClient,
    query: str,
    source_filter: str | None,
) -> None:
    print("=" * 70)
    print("用户问题：", query)
    print("业务分类：", source_filter or "全部")

    with client.websocket_connect("/api/stream") as websocket:
        websocket.send_json(
            {
                "query": query,
                "source_filter": source_filter,
            }
        )

        while True:
            event = websocket.receive_json()
            event_type = event.get("type")

            if event_type == "token":
                print(
                    event.get("content", ""),
                    end="",
                    flush=True,
                )
            elif event_type == "done":
                print()
                print("回答路由：", event.get("route"))
                print("处理完成")
                break
            elif event_type == "error":
                print()
                print("流式错误：", event.get("message"))
                break


def main() -> None:
    with TestClient(app) as client:
        run_stream_case(
            client,
            "校园智答支持哪些业务分类？",
            None,
        )
        run_stream_case(
            client,
            "宿舍设施损坏应该怎么报修？",
            "dorm",
        )


if __name__ == "__main__":
    main()

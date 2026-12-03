from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app import app


def send_and_consume(
    websocket,
    query: str,
    session_id: str,
) -> dict:
    websocket.send_json(
        {
            "query": query,
            "source_filter": None,
            "session_id": session_id,
        }
    )
    done_event = None

    while True:
        event = websocket.receive_json()

        if event.get("type") == "token":
            print(event.get("content", ""), end="")
        elif event.get("type") == "done":
            done_event = event
            break
        elif event.get("type") == "error":
            raise RuntimeError(event.get("message"))

    print()
    return done_event or {}


def main() -> None:
    with TestClient(app) as client:
        session_response = client.post(
            "/api/create_session"
        )
        session_id = session_response.json()["session_id"]
        print("会话ID：", session_id)

        with client.websocket_connect(
            "/api/stream"
        ) as websocket:
            first_result = send_and_consume(
                websocket,
                "校园智答支持哪些业务分类？",
                session_id,
            )

        with client.websocket_connect(
            "/api/stream"
        ) as websocket:
            second_result = send_and_consume(
                websocket,
                "什么是机器学习？",
                session_id,
            )

        history_response = client.get(
            f"/api/history/{session_id}"
        )
        history_data = history_response.json()

        print("=" * 70)
        print("第一轮路由：", first_result.get("route"))
        print("第二轮路由：", second_result.get("route"))
        print("历史HTTP状态：", history_response.status_code)
        print("历史总数：", history_data["total"])

        for index, message in enumerate(
            history_data["messages"],
            start=1,
        ):
            print("=" * 70)
            print("历史序号：", index)
            print("问题：", message["question"])
            print("路由：", message["route"])
            print("来源：", message["source"])
            print("回答：", message["answer"][:100])


if __name__ == "__main__":
    main()

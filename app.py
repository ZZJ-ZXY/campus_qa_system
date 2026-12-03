from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
import uuid

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import (
    iterate_in_threadpool,
    run_in_threadpool,
)

from base.config import config
from base.logger import logger
from faq.conversation_store import ConversationStore
from qa_system import IntegratedQASystem


STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时加载问答服务，退出时释放连接。"""
    logger.info("FastAPI开始加载问答系统")
    app.state.qa_system = IntegratedQASystem()
    app.state.conversation_store = ConversationStore()
    logger.info("FastAPI问答系统加载完成")

    try:
        yield
    finally:
        app.state.qa_system.close()
        logger.info("FastAPI问答系统已关闭")


app = FastAPI(
    title="校园智答API",
    description="基于FAQ与RAG的高校事务智能问答系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static",
)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    source_filter: str | None = None
    session_id: str | None = None


class StreamRequest(BaseModel):
    query: str = Field(min_length=1)
    source_filter: str | None = None
    session_id: str | None = None


@app.get("/health")
async def health_check() -> dict:
    return {
        "status": "healthy",
        "service": "campus_qa",
    }


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={
            "Cache-Control": (
                "no-cache, no-store, must-revalidate"
            )
        },
    )


@app.get("/api/sources")
async def get_sources() -> dict:
    sources = [
        {
            "code": source,
            "label": config.SOURCE_LABELS.get(source, source),
        }
        for source in config.VALID_SOURCES
    ]
    return {"sources": sources}


@app.post("/api/create_session")
async def create_session() -> dict:
    return {"session_id": str(uuid.uuid4())}


@app.get("/api/history/{session_id}")
async def get_history(
    session_id: str,
    request: Request,
) -> dict:
    store: ConversationStore = (
        request.app.state.conversation_store
    )
    messages = await run_in_threadpool(
        store.fetch_session_messages,
        session_id,
    )
    return {
        "session_id": session_id,
        "messages": messages,
        "total": len(messages),
    }


@app.get("/api/sessions")
async def get_sessions(request: Request) -> dict:
    store: ConversationStore = (
        request.app.state.conversation_store
    )
    sessions = await run_in_threadpool(
        store.fetch_sessions
    )
    return {
        "sessions": sessions,
        "total": len(sessions),
    }


@app.post("/api/chat")
async def chat(
    request_body: ChatRequest,
    request: Request,
) -> dict:
    if (
        request_body.source_filter
        and request_body.source_filter not in config.VALID_SOURCES
    ):
        raise HTTPException(
            status_code=400,
            detail="非法业务分类",
        )

    qa_system: IntegratedQASystem = (
        request.app.state.qa_system
    )
    store: ConversationStore = (
        request.app.state.conversation_store
    )
    start_time = time.perf_counter()

    try:
        history = []

        if request_body.session_id:
            history = await run_in_threadpool(
                store.fetch_recent_history,
                request_body.session_id,
            )

        result = await run_in_threadpool(
            qa_system.answer,
            request_body.query,
            request_body.source_filter,
            history,
        )

        if request_body.session_id:
            await run_in_threadpool(
                store.save_conversation,
                request_body.session_id,
                request_body.query,
                result["answer"],
                result["route"],
                result.get("source")
                or request_body.source_filter,
                int(
                    (time.perf_counter() - start_time)
                    * 1000
                ),
            )
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error
    except Exception as error:
        logger.exception("API问答处理失败")
        raise HTTPException(
            status_code=500,
            detail="问答处理失败",
        ) from error

    return {
        "success": True,
        "query": request_body.query,
        "source_filter": request_body.source_filter,
        **result,
    }


@app.websocket("/api/stream")
async def stream_chat(websocket: WebSocket) -> None:
    await websocket.accept()
    request_id = str(uuid.uuid4())

    try:
        request_data = await websocket.receive_json()
        request_body = StreamRequest.model_validate(request_data)

        if (
            request_body.source_filter
            and request_body.source_filter
            not in config.VALID_SOURCES
        ):
            raise ValueError("非法业务分类")

        await websocket.send_json(
            {
                "type": "start",
                "request_id": request_id,
            }
        )

        qa_system: IntegratedQASystem = (
            websocket.app.state.qa_system
        )
        store: ConversationStore = (
            websocket.app.state.conversation_store
        )
        history = []

        if request_body.session_id:
            history = await run_in_threadpool(
                store.fetch_recent_history,
                request_body.session_id,
            )

        start_time = time.perf_counter()
        event_iterator = qa_system.stream_answer(
            query=request_body.query,
            source_filter=request_body.source_filter,
            history=history,
        )

        async for event in iterate_in_threadpool(
            event_iterator
        ):
            event["request_id"] = request_id

            if (
                event.get("type") == "done"
                and request_body.session_id
            ):
                await run_in_threadpool(
                    store.save_conversation,
                    request_body.session_id,
                    request_body.query,
                    event.get("answer", ""),
                    event.get("route", "unknown"),
                    event.get("source")
                    or request_body.source_filter,
                    int(
                        (time.perf_counter() - start_time)
                        * 1000
                    ),
                )

            await websocket.send_json(event)
    except WebSocketDisconnect:
        logger.info("WebSocket客户端断开：%s", request_id)
    except (ValueError, json.JSONDecodeError) as error:
        await websocket.send_json(
            {
                "type": "error",
                "request_id": request_id,
                "message": str(error),
            }
        )
    except Exception:
        logger.exception("WebSocket问答处理失败")
        await websocket.send_json(
            {
                "type": "error",
                "request_id": request_id,
                "message": "问答处理失败，请稍后重试",
            }
        )
    finally:
        try:
            await websocket.close()
        except RuntimeError:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8080,
        reload=False,
    )

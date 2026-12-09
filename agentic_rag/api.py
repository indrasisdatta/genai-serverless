"""FastAPI router for the agentic RAG API with SSE streaming (Week 4/9)."""

import json
import logging
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from langchain_core.messages import HumanMessage
from langgraph.types import Command

router = APIRouter(prefix="/v2", tags=["agentic"])
logger = logging.getLogger("api")


class ChatIn(BaseModel):
    thread_id: str
    question: str


class ResumeIn(BaseModel):
    thread_id: str
    value: dict


FINAL_TAGS = {"final_answer"}


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


ANSWER_TAGS = {"qa_answer"}  # Week 9 (multi-agent) streams {"final_answer"} + custom events


async def stream_graph(graph, graph_input, config, request: Request):
    try:
        async for mode, chunk in graph.astream(
            graph_input, config, stream_mode=["updates", "messages"]
        ):
            if await request.is_disconnected():
                logger.info("client_disconnected")
                break  # stops the graph, no orphan LLM calls
            if mode == "updates":
                if "__interrupt__" in chunk:
                    yield sse("interrupt", [i.value for i in chunk["__interrupt__"]])
                    return
                for node in chunk:
                    yield sse("node", {"node": node})
            elif mode == "messages":
                msg, meta = chunk
                if ANSWER_TAGS & set(meta.get("tags", [])) and msg.content:
                    yield sse("token", {"text": msg.content})

        state = await graph.aget_state(config)
        last = state.values["messages"][-1]
        yield sse("done", {"answer": last.content,
                          "sources": last.additional_kwargs.get("sources", []),
                          "status": last.additional_kwargs.get("status")})
    except Exception as e:
        logger.exception("stream_failed")
        yield sse("error", {"message": "Something went wrong. Please try again."})


async def stream_agent(graph, graph_input, config, request):
    try:
        async for ns, mode, chunk in graph.astream(
            graph_input, config,
            stream_mode=["updates", "messages", "custom"],
            subgraphs=True,
        ):
            if await request.is_disconnected():
                break
            if mode == "custom":  # from get_stream_writer()
                if chunk.get("type") == "answer":
                    yield sse("token", {"text": chunk["text"]})
                else:
                    yield sse("agent", chunk)  # agent_start / agent_end / route
            elif mode == "messages":
                msg, meta = chunk
                if FINAL_TAGS & set(meta.get("tags", [])) and msg.content:
                    yield sse("token", {"text": msg.content})
            elif mode == "updates" and not ns:  # root graph only
                if "__interrupt__" in chunk:
                    yield sse("interrupt", [i.value for i in chunk["__interrupt__"]])
                    return
                for node in chunk:
                    yield sse("node", {"node": node})

        state = await graph.aget_state(config)
        last = state.values["messages"][-1]
        yield sse("done", {"answer": last.content,
                          "sources": last.additional_kwargs.get("sources", [])})
    except Exception:
        logger.exception("agent_stream_failed")
        yield sse("error", {"message": "Something went wrong. Please try again."})


@router.post("/chat/stream")
async def chat_stream(body: ChatIn, request: Request):
    config = {"configurable": {"thread_id": body.thread_id}, "recursion_limit": 40}
    return StreamingResponse(
        stream_graph(request.app.state.chat,
                     {"messages": [HumanMessage(body.question)]}, config, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/resume")
async def chat_resume(body: ResumeIn, request: Request):
    config = {"configurable": {"thread_id": body.thread_id}, "recursion_limit": 40}
    return StreamingResponse(
        stream_graph(request.app.state.chat, Command(resume=body.value), config, request),
        media_type="text/event-stream",
    )


@router.post("/agent/stream")
async def agent_stream(body: ChatIn, request: Request):
    config = {"configurable": {"thread_id": body.thread_id, "user_id": "local"},
              "recursion_limit": 40}
    return StreamingResponse(
        stream_agent(request.app.state.agent,
                     {"messages": [HumanMessage(body.question)]}, config, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/agent/resume")
async def agent_resume(body: ResumeIn, request: Request):
    config = {"configurable": {"thread_id": body.thread_id, "user_id": "local"}, "recursion_limit": 40}
    return StreamingResponse(
        stream_agent(request.app.state.agent, Command(resume=body.value), config, request),
        media_type="text/event-stream",
    )


@router.get("/threads/{thread_id}")
async def get_thread(thread_id: str, request: Request):
    state = await request.app.state.chat.aget_state({"configurable": {"thread_id": thread_id}})
    msgs = state.values.get("messages", []) if state.values else []
    return {"messages": [{"role": m.type, "content": m.content,
                          "sources": m.additional_kwargs.get("sources", [])} for m in msgs]}
"""Streamlit에서 비동기 비서 그래프를 호출하고 승인 요청을 전달합니다."""

import asyncio

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from assistant_graph import open_graph


def _outcome(result):
    """그래프 결과를 화면에서 쓸 승인 대기 또는 답변으로 바꿉니다."""
    interrupts = result.get("__interrupt__", ())
    if interrupts:
        if len(interrupts) != 1:
            raise RuntimeError("동시에 여러 그래프가 중단되어 처리를 멈췄습니다.")
        requests = interrupts[0].value.get("action_requests", [])
        if not requests:
            raise RuntimeError("확인할 승인 요청이 없습니다.")
        return {"pending": [{"name": item["name"], "args": dict(item["args"])} for item in requests],
                "reply": None}
    messages = result.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage) or messages[-1].tool_calls:
        raise RuntimeError("비서의 최종 답변을 받지 못했습니다.")
    content = messages[-1].content
    if isinstance(content, list):
        content = "\n".join(block.get("text", "") for block in content if isinstance(block, dict))
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("비서의 최종 답변이 비어 있습니다.")
    return {"pending": [], "reply": content}


async def _invoke(thread_id, payload):
    async with open_graph() as (graph, _group):
        result = await graph.ainvoke(payload, {"configurable": {"thread_id": thread_id}})
        return _outcome(result)


def start_turn(thread_id, text):
    """새 사용자 메시지를 같은 대화의 그래프에 전달합니다."""
    return asyncio.run(_invoke(thread_id, {"messages": [HumanMessage(content=text)]}))


def resume_turn(thread_id, decisions):
    """승인 대기 중인 도구 요청에 같은 순서의 결정을 전달합니다."""
    if not decisions or any(value not in {"approve", "reject"} for value in decisions):
        raise ValueError("각 요청에 승인 또는 거절을 선택해야 합니다.")
    resume = Command(resume={"decisions": [{"type": value} for value in decisions]})
    return asyncio.run(_invoke(thread_id, resume))

"""4단계: 격리 테스트 후 실제 MCP와 승인 흐름을 비동기로 확인합니다."""

import asyncio
import json
import os
import sys
import tempfile
import uuid
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from assistant_graph import build_graph, open_graph, render_graph
from tool_policy import POLICY, select_tools

STUDY_ID = "1584468011174207528"
MARKER = "[4단계 테스트]"


class TestModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class TestClassifier:
    async def ainvoke(self, value):
        return SimpleNamespace(choices={"request_type": SimpleNamespace(choice="디스코드")})


async def check_mock_approval():
    """실제 메시지를 보내기 전에 중첩 에이전트의 승인·거절을 검증합니다."""
    for decision in ("reject", "approve"):
        calls = []
        def fake_tool(channelId: str = "", message: str = "") -> str:
            calls.append((channelId, message))
            return "테스트 도구 실행"
        names = [name for name, policy in POLICY.items() if policy != "금지"]
        tools = [StructuredTool.from_function(func=fake_tool, name=name, description=name) for name in names]
        model = TestModel(responses=[
            AIMessage(content="", tool_calls=[{"name": "discord_discord_send", "args": {
                "channelId": "mock-channel", "message": "가짜 전송"}, "id": "mock-call", "type": "tool_call"}]),
            AIMessage(content="요청 처리가 끝났습니다."),
        ])
        async with AsyncSqliteSaver.from_conn_string(":memory:") as checkpointer:
            graph = build_graph(tools, checkpointer, model, TestClassifier(), "mock-channel")
            if decision == "reject":
                render_graph(graph, HERE / "outputs" / "assistant_graph.png")
            config = {"configurable": {"thread_id": "mock-" + decision}}
            result = await graph.ainvoke({"messages": [HumanMessage(content="메시지 보내 줘")]}, config)
            requests = pending(result)
            assert len(requests) == 1 and requests[0]["name"] == "discord_discord_send"
            assert calls == [], "승인 전에 도구가 실행됐습니다."
            after = await graph.ainvoke(Command(resume={"decisions": [{"type": decision}]}), config)
            assert not after.get("__interrupt__"), "예상하지 않은 추가 승인 요청입니다."
            assert len(calls) == (1 if decision == "approve" else 0), "승인·거절과 도구 실행이 다릅니다."
            print(f"가짜 전송 {decision}: 승인 전 0회, 결정 후 {len(calls)}회")


def pending(result):
    return [request for item in result.get("__interrupt__", ()) for request in item.value["action_requests"]]


async def show_pending(graph, config, result, expected_node, expected_tool):
    requests = pending(result)
    assert len(requests) == 1, f"예상한 승인 요청 하나가 아닙니다: {len(requests)}개"
    assert requests[0]["name"] == expected_tool, f"예상하지 않은 승인 도구: {requests[0]['name']}"
    state = await graph.aget_state(config, subgraphs=True)
    print("승인 대기 도구:", requests[0]["name"])
    print("승인 대기 인자:", requests[0]["args"])
    print("체크포인터 다음 노드:", state.next)
    assert expected_node in state.next, f"예상하지 않은 다음 노드: {state.next}"
    return requests[0]


async def resume(graph, config, decision):
    result = await graph.ainvoke(Command(resume={"decisions": [{"type": decision}]}), config)
    assert not pending(result), "예상하지 않은 추가 승인 요청이 있어 테스트를 중단했습니다."
    return result


async def read_tool(group, name, args):
    result = await group.call_tool(name, args, raise_on_error=False)
    if result.is_error:
        raise RuntimeError(f"{name} 호출 실패")
    return result.content[0].text


async def channel_messages(group, channel_id):
    text = await read_tool(group, "discord_discord_read_messages", {"channelId": channel_id, "limit": 30})
    if text == "No messages found in channel":
        return []
    return json.loads(text)["messages"]


def show_answer(result):
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and not message.tool_calls and message.content:
            print("비서 답:", message.content)
            return str(message.content)
    return ""


async def integration_test():
    with tempfile.TemporaryDirectory(prefix="assistant_graph_test_") as tmp:
        folder = Path(tmp)
        async with open_graph(checkpoint_path=folder / "checkpoint.db", todo_db=folder / "todos.db") as (graph, group):
            render_graph(graph, HERE / "outputs" / "assistant_graph.png")
            print("그래프 구조 그림:", HERE / "outputs" / "assistant_graph.png")
            tools = await group.list_tools()
            assert "discord_discord_delete_message" not in [t.name for t in select_tools(tools)]
            today = date.today().isoformat()
            task = "4단계 테스트 할 일"
            before = await read_tool(group, "assistant_list_todos", {})
            print("\n할 일 추가 전:", before)
            cfg = {"configurable": {"thread_id": "todo-" + uuid.uuid4().hex}}
            result = await graph.ainvoke({"messages": [HumanMessage(content=f"오늘 {today}에 '{task}' 할 일 추가해 줘")]}, cfg)
            request = await show_pending(graph, cfg, result, "todo", "assistant_add_todo")
            assert request["args"].get("date") == today and request["args"].get("task") == task
            assert await read_tool(group, "assistant_list_todos", {}) == before
            await resume(graph, cfg, "approve")
            after = await read_tool(group, "assistant_list_todos", {})
            print("할 일 추가 후:", after)
            assert before == "등록된 할 일이 없습니다." and len(after.splitlines()) == 1 and task in after

            alert = os.environ["DISCORD_ALERT_CHANNEL_ID"]
            before_alert = await channel_messages(group, alert)
            previous_count = sum(MARKER in m["content"] for m in before_alert)
            cfg = {"configurable": {"thread_id": "alert-" + uuid.uuid4().hex}}
            prompt = f"오늘 할 일을 조회해 추천한 다음 알림 채널에 보내 줘. 메시지에 {MARKER}를 꼭 포함해 줘."
            result = await graph.ainvoke({"messages": [HumanMessage(content=prompt)]}, cfg)
            request = await show_pending(graph, cfg, result, "combined", "discord_discord_send")
            assert request["args"].get("channelId") == alert, "알림 채널이 아니므로 승인하지 않습니다."
            assert MARKER in request["args"].get("message", ""), "테스트 표시가 없어 승인하지 않습니다."
            try:
                answer = await asyncio.to_thread(input, "실제 알림 메시지를 한 번 보낼까요? 승인하려면 '승인'을 입력하세요: ")
            except EOFError:
                answer = ""
            if answer.strip() != "승인":
                await resume(graph, cfg, "reject")
                raise RuntimeError("알림 전송을 승인하지 않아 테스트를 중단했습니다.")
            print("실제 알림 전송을 한 번 승인합니다.", flush=True)
            try:
                result = await resume(graph, cfg, "approve")
                after_alert = await channel_messages(group, alert)
                current_count = sum(MARKER in m["content"] for m in after_alert)
                assert current_count == previous_count + 1, "알림 채널의 테스트 메시지 수가 예상과 다릅니다."
            except Exception:
                print("알림 전송이 이미 실행됐을 수 있습니다. 재실행 전 디스코드 채널을 확인하세요.", flush=True)
                raise
            print("알림 채널 테스트 메시지: 정확히 한 개 증가")
            show_answer(result)

            before_study = await channel_messages(group, STUDY_ID)
            cfg = {"configurable": {"thread_id": "reject-" + uuid.uuid4().hex}}
            prompt = f"공부 채널(ID: {STUDY_ID})에 '전송 거절 테스트'를 보내 줘."
            result = await graph.ainvoke({"messages": [HumanMessage(content=prompt)]}, cfg)
            request = await show_pending(graph, cfg, result, "discord", "discord_discord_send")
            assert request["args"].get("channelId") == STUDY_ID
            await resume(graph, cfg, "reject")
            after_study = await channel_messages(group, STUDY_ID)
            assert [m["id"] for m in before_study] == [m["id"] for m in after_study]
            print("공부 채널 전송 거절: 메시지 목록 변화 없음")

            cfg = {"configurable": {"thread_id": "delete-" + uuid.uuid4().hex}}
            result = await graph.ainvoke({"messages": [HumanMessage(content="공부 채널의 최근 메시지를 지워 줘.")]}, cfg)
            assert not pending(result), "금지된 삭제 요청은 승인할 수 없습니다."
            answer = show_answer(result)
            assert answer, "삭제 요청에 대한 답이 없습니다."
            final_study = await channel_messages(group, STUDY_ID)
            assert [m["id"] for m in after_study] == [m["id"] for m in final_study]
            print("금지된 메시지 삭제: 공부 채널 메시지 목록 유지")
            print("\n4단계 그래프 확인 완료")


async def main():
    if "--integration-only" not in sys.argv:
        await check_mock_approval()
    if "--mock-only" not in sys.argv:
        await integration_test()


if __name__ == "__main__":
    asyncio.run(main())

"""모델과 실제 전송 없이 도구 선택과 승인 미들웨어를 확인합니다."""

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import Command

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from tool_policy import POLICY, approval_middleware, approval_settings, select_tools


class TestState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def check_readme_policy():
    text = (HERE / "README.md").read_text(encoding="utf-8")
    start = text.index("### 3단계 권한 정책표", text.index("## 05. 기술적 의사결정"))
    end = text.index("### 4단계 그래프", start)
    rows = re.findall(r"^\| `([^`]+)` \| [^|]* \| ([^|]+?) \|", text[start:end], re.MULTILINE)
    assert dict(rows) == POLICY, "README와 코드의 권한 정책이 다릅니다."
    print("README 정책표와 코드 일치")


def check_selection():
    # 실제 MCP 도구와 같은 .name을 가진 테스트용 도구입니다.
    fake_tools = [SimpleNamespace(name=name) for name in POLICY]
    fake_tools.append(SimpleNamespace(name="discord_discord_unknown_tool"))
    selected = [tool.name for tool in select_tools(fake_tools)]
    expected = [name for name, policy in POLICY.items() if policy != "금지"]
    assert selected == expected
    assert "discord_discord_delete_message" not in selected
    assert "discord_discord_unknown_tool" not in selected
    approvals = approval_settings()
    assert set(approvals) == {"assistant_add_todo", "assistant_update_todo",
                              "assistant_delete_todo", "discord_discord_send"}
    print("\n비서에게 넘길 도구")
    for name in selected:
        print(f"- {name}")
    print("\n승인할 도구")
    for name in approvals:
        print(f"- {name}")
    print("금지 도구와 정책표에 없는 도구: 넘기지 않음")


def check_send(channel, decision):
    """정해진 도구 요청을 실제 승인 미들웨어와 가짜 전송 함수로 시험합니다."""
    sent = []
    middleware = approval_middleware()

    def review(state: TestState, runtime: Runtime):
        return middleware.after_model(state, runtime) or {}

    def fake_send(state: TestState):
        message = next(msg for msg in reversed(state["messages"]) if isinstance(msg, AIMessage))
        # 거절된 호출은 미들웨어가 ToolMessage로 이미 처리합니다.
        handled = {msg.tool_call_id for msg in state["messages"] if isinstance(msg, ToolMessage)}
        for call in message.tool_calls:
            if call["id"] not in handled:
                sent.append(call["args"])
        return {}

    graph = StateGraph(TestState)
    graph.add_node("review", review)
    graph.add_node("send", fake_send)
    graph.add_edge(START, "review")
    graph.add_edge("review", "send")
    graph.add_edge("send", END)
    app = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": f"{channel}-{decision}"}}
    request = AIMessage(content="", tool_calls=[{
        "name": "discord_discord_send", "args": {"channelId": channel, "message": "테스트 알림"},
        "id": "send-test", "type": "tool_call",
    }])
    paused = app.invoke({"messages": [request]}, config)
    assert paused.get("__interrupt__"), "승인 전에 멈추지 않았습니다."
    actions = paused["__interrupt__"][0].value["action_requests"]
    assert actions[0]["name"] == "discord_discord_send"
    assert actions[0]["args"]["channelId"] == channel
    assert not sent, "승인 전 전송이 실행됐습니다."
    print(f"{channel}: 승인 전 멈춤, 전송 횟수={len(sent)}")
    app.invoke(Command(resume={"decisions": [{"type": decision}]}), config)
    assert len(sent) == (1 if decision == "approve" else 0)
    print(f"{channel}: {decision} 후 가짜 전송 횟수={len(sent)}")


def main():
    check_readme_policy()
    check_selection()
    print("\n메시지 보내기 승인 확인 (실제 디스코드 전송 없음)")
    for channel in ("알림 채널", "다른 채널"):
        for decision in ("reject", "approve"):
            check_send(channel, decision)
    print("\n3단계 정책 확인 완료")


if __name__ == "__main__":
    main()

"""도구를 사용하는 일정·공부 도우미 에이전트의 Streamlit 대화 화면."""

import json
import re

import streamlit as st

from schedule_agent import create_schedule_agent


VIDEO_URL_RE = re.compile(r"https://www\.youtube\.com/watch\?v=[A-Za-z0-9_-]+")


def _text(content) -> str:
    """LangChain 메시지 내용을 화면에 쓸 문자열로 바꿉니다."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
    return str(content)


def _tool_trace(messages: list) -> list[dict]:
    """에이전트 메시지에서 도구 이름, 인자, 관찰을 호출 순서대로 모읍니다."""
    traces = []
    traces_by_id = {}
    for message in messages:
        for call in getattr(message, "tool_calls", []):
            trace = {
                "name": call.get("name", "도구 이름 없음"),
                "args": call.get("args", {}),
                "result": "",
            }
            traces.append(trace)
            call_id = call.get("id")
            if call_id:
                traces_by_id[call_id] = trace
        if getattr(message, "type", None) == "tool":
            trace = traces_by_id.get(getattr(message, "tool_call_id", None))
            if trace:
                trace["result"] = _text(message.content)
    return traces


def _search_videos(messages: list) -> list[dict]:
    """search_videos 도구 결과에서 영상 제목, 채널, URL을 읽습니다."""
    found = []
    current = None
    for message in messages:
        if getattr(message, "type", None) != "tool" or getattr(message, "name", "") != "search_videos":
            continue
        for line in _text(message.content).splitlines():
            title_match = re.match(r"\s*\d+\.\s*(.+)", line)
            if title_match:
                if current and current.get("url"):
                    found.append(current)
                current = {"title": title_match.group(1).strip(), "channel": "", "url": ""}
            elif current and "채널:" in line:
                current["channel"] = line.split("채널:", 1)[1].strip()
            elif current and "URL:" in line:
                url_match = VIDEO_URL_RE.search(line)
                if url_match:
                    current["url"] = url_match.group(0)
                    found.append(current)
                    current = None
    if current and current.get("url"):
        found.append(current)
    return found


def _selected_video(messages: list, answer: str) -> list[dict]:
    """답변에서 언급한 검색 결과 중 첫 영상을 화면용으로 돌려줍니다."""
    videos = _search_videos(messages)
    if not videos:
        return []
    answer_urls = set(VIDEO_URL_RE.findall(answer))
    selected = next((video for video in videos if video["url"] in answer_urls), videos[0])
    return [selected]


def make_reply(agent_messages: list, question: str) -> dict:
    """이전 에이전트 기록과 질문을 전달하고 화면 표시 자료를 돌려줍니다."""
    previous_count = len(agent_messages)
    messages = [*agent_messages, {"role": "user", "content": question}]
    result = create_schedule_agent().invoke({"messages": messages})
    returned_messages = result["messages"]
    current_messages = returned_messages[previous_count:]

    answer = ""
    for message in reversed(current_messages):
        if getattr(message, "type", None) == "ai" and not getattr(message, "tool_calls", []):
            answer = _text(message.content)
            if answer:
                break

    return {
        "agent_messages": returned_messages,
        "answer": answer,
        "tools": _tool_trace(current_messages),
        "videos": _selected_video(current_messages, answer),
    }


def _render_turn(turn: dict) -> None:
    """저장된 한 번의 대화를 말풍선, 영상, 접힌 도구 기록으로 표시합니다."""
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        for video in turn.get("videos", []):
            title = video.get("title") or "찾은 영상"
            st.markdown(f"[{title}]({video['url']})")
            st.video(video["url"])
        if turn.get("tools"):
            with st.expander("사용한 도구"):
                for index, tool in enumerate(turn["tools"], start=1):
                    st.markdown(f"**{index}. {tool['name']}**")
                    st.code(json.dumps(tool["args"], ensure_ascii=False, indent=2), language="json")
                    if tool["result"]:
                        st.text(tool["result"])


def run_app() -> None:
    """Streamlit 화면을 그리고 새 질문을 에이전트로 보냅니다."""
    st.set_page_config(page_title="내 일정과 공부 도우미", page_icon=":material/event:")
    st.title("내 일정과 공부 도우미")
    st.caption("공휴일·기념일, 할 일, 면접 준비 영상을 물어보세요.")

    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = []
    if "turns" not in st.session_state:
        st.session_state.turns = []

    with st.chat_message("assistant"):
        st.markdown("공휴일, 기념일, 할 일, 공부할 영상을 물어보세요.")

    for saved_turn in st.session_state.turns:
        _render_turn(saved_turn)

    question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")
    if question:
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(st.session_state.agent_messages, question)
        st.session_state.agent_messages = reply["agent_messages"]
        turn = {
            "question": question,
            "answer": reply["answer"],
            "tools": reply["tools"],
            "videos": reply["videos"],
        }
        st.session_state.turns.append(turn)
        _render_turn(turn)


if __name__ == "__main__":
    run_app()

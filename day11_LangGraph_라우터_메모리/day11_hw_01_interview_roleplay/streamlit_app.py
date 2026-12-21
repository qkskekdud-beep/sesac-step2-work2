"""면접 세션을 체크포인터에 저장하고 대화 화면에서 이어 간다."""
import os
import sqlite3
from contextlib import closing

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from interview_graph import build_graph
from session_store import DB_PATH, create_session, initialize_sessions_table, list_sessions, touch_session, update_session_interviewer


def config_for(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def session_label(session, state):
    interviewer = state.get("interviewer") or session.get("interviewer") or "면접관 선택 전"
    scores = state.get("scores", [])
    score = f"평균 {sum(scores) / len(scores):.1f}점" if scores else "채점 전"
    created = session["created_at"].replace("T", " ")[:16]
    return f"{session['company']} · {session['job']} | {interviewer} | 채점 완료 {state.get('round', 0)}/5 | {score} | 생성 {created} UTC"


st.set_page_config(page_title="면접 롤플레잉", page_icon=":material/record_voice_over:", initial_sidebar_state="expanded")
st.title("면접 롤플레잉")

missing = [name for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY") if not os.getenv(name)]
if missing:
    st.warning(f"저장소 맨 위 .env에 {', '.join(missing)}를 적고 앱을 다시 켜 주세요.")
    st.stop()

initialize_sessions_table()
with closing(sqlite3.connect(DB_PATH, check_same_thread=False)) as connection:
    saver = SqliteSaver(connection)
    saver.setup()
    graph = build_graph(checkpointer=saver)

    with st.sidebar:
        st.header("새 면접")
        company = st.text_input("회사")
        job = st.text_input("직무")
        if st.button("새 세션 시작", use_container_width=True):
            if not company.strip() or not job.strip():
                st.error("회사와 직무를 모두 입력해 주세요.")
            else:
                new_session = create_session(company.strip(), job.strip())
                st.session_state.session_choice = new_session["thread_id"]

        st.header("세션 목록")
        sessions = list_sessions()
        by_id = {item["thread_id"]: item for item in sessions}
        states = {thread_id: graph.get_state(config_for(thread_id)).values for thread_id in by_id}
        if sessions:
            if st.session_state.get("session_choice") not in by_id:
                st.session_state.session_choice = sessions[0]["thread_id"]
            selected = st.selectbox("이어 할 면접", options=list(by_id), key="session_choice",
                format_func=lambda thread_id: session_label(by_id[thread_id], states[thread_id]))
            st.session_state.active_thread_id = selected
        else:
            st.info("회사와 직무를 입력해 첫 세션을 만들어 주세요.")
            selected = None

    if selected is None:
        st.info("왼쪽에서 새 면접 세션을 시작해 주세요.")
    else:
        session = by_id[selected]
        state = states[selected]
        interviewer = state.get("interviewer") or "면접관 선택 전"
        scores = state.get("scores", [])
        score_text = ", ".join(f"{score}점" for score in scores) if scores else "채점 전"
        if scores:
            score_text += f" · 평균 {sum(scores) / len(scores):.1f}점"
        st.subheader(f"{session['company']} · {session['job']}")
        st.caption(f"{interviewer} · 채점 완료 {state.get('round', 0)}/5 · {score_text}")

        if not state.get("messages"):
            with st.chat_message("assistant"):
                st.markdown("기술, 인성, 압박 중 면접관을 골라 주세요.")
        for message in state.get("messages", []):
            if isinstance(message, (HumanMessage, AIMessage)):
                with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
                    st.markdown(message.content)

        if prompt := st.chat_input("면접관을 고르거나 답변을 입력해 주세요"):
            new_input = {"messages": [HumanMessage(prompt)]}
            if not state:
                new_input.update({"company": session["company"], "job": session["job"]})
            with st.spinner("면접관이 답변을 준비하고 있습니다..."):
                result = graph.invoke(new_input, config_for(selected))
                if result.get("interviewer"):
                    update_session_interviewer(selected, result["interviewer"])
                else:
                    touch_session(selected)
            st.rerun()
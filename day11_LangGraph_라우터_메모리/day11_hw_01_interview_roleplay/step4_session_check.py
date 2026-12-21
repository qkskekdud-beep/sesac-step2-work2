"""두 세션을 체크포인트에 저장하고 새 연결에서 이어 간다."""

import json
import sqlite3
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from interview_graph import build_graph
from session_store import DB_PATH, create_session, initialize_sessions_table, list_sessions, touch_session, update_session_interviewer
from step3_check import make_sample_answer


def config(session):
    return {"configurable": {"thread_id": session["thread_id"]}}


def snapshot(graph, session):
    state = graph.get_state(config(session)).values
    return {"thread_id": session["thread_id"], "company": state.get("company"), "job": state.get("job"),
            "interviewer": state.get("interviewer"), "round": state.get("round", 0), "scores": state.get("scores", [])}


def answer(graph, session):
    state = graph.get_state(config(session)).values
    reply = make_sample_answer(state["current_question"])
    graph.invoke({"messages": [HumanMessage(reply)]}, config(session))
    touch_session(session["thread_id"])


def main():
    initialize_sessions_table()
    sessions = [create_session("네이버", "백엔드 개발자"), create_session("카카오", "백엔드 개발자")]
    with sqlite3.connect(DB_PATH, check_same_thread=False) as connection:
        saver = SqliteSaver(connection)
        saver.setup()
        graph = build_graph(checkpointer=saver)
        for session in sessions:
            state = graph.invoke({"company": session["company"], "job": session["job"],
                                  "messages": [HumanMessage("기술 면접관으로 할게요")]}, config(session))
            update_session_interviewer(session["thread_id"], state["interviewer"])
            for _ in range(2):
                answer(graph, session)
    connection.close()

    with sqlite3.connect(DB_PATH, check_same_thread=False) as connection:
        saver = SqliteSaver(connection)
        saver.setup()
        graph = build_graph(checkpointer=saver)
        before = [snapshot(graph, session) for session in sessions]
        assert all(item["round"] == 2 and len(item["scores"]) == 2 for item in before), before
        rows = list_sessions()
        answer(graph, sessions[0])
        after = [snapshot(graph, session) for session in sessions]
        assert after[0]["round"] == 3 and len(after[0]["scores"]) == 3, after
        assert after[1] == before[1], (before, after)
    connection.close()

    result = {"세션_목록": rows, "새_연결_복원": before, "한_세션_추가_진행_후": after}
    output = Path(__file__).resolve().parent / "outputs" / "step4-session-check.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()

"""SqliteSaver에 세션 상태를 저장한 뒤 새 연결에서 읽는 4단계 작은 시험."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from interview_graph import build_graph


HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "checkpoint.db"
OUTPUT_PATH = HERE / "outputs" / "step4-storage-check.json"
THREAD_ID = "day11-step4-storage-test-001"
CONFIG = {"configurable": {"thread_id": THREAD_ID}}


def main() -> None:
    initial_state: dict[str, Any] = {
        "company": "네이버",
        "job": "백엔드 개발자",
        "interviewer": None,
        "messages": [HumanMessage("기술 면접관으로 할게요")],
        "intent": "",
        "current_question": None,
        "asked_questions": [],
        "asked_topics": [],
        "round": 0,
        "scores": [],
        "evaluations": [],
        "report": None,
        "report_shown": False,
        "interviewer_selected_this_turn": False,
    }

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        checkpointer.setup()
        graph = build_graph(checkpointer=checkpointer)
        graph.invoke(initial_state, config=CONFIG)

    with sqlite3.connect(DB_PATH) as connection:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]

    # Open a new saver and connection, then load the same thread's latest state.
    with SqliteSaver.from_conn_string(str(DB_PATH)) as new_checkpointer:
        new_graph = build_graph(checkpointer=new_checkpointer)
        snapshot = new_graph.get_state(CONFIG)
        values = snapshot.values
        restored = {
            "company": values.get("company"),
            "job": values.get("job"),
            "interviewer": values.get("interviewer"),
            "round": values.get("round"),
            "scores": values.get("scores"),
            "current_question": values.get("current_question"),
            "asked_questions": values.get("asked_questions"),
        }

    result = {
        "database": str(DB_PATH),
        "thread_id": THREAD_ID,
        "tables": tables,
        "saved_state_read_using_new_connection": restored,
    }
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))
    print(f"\n저장: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

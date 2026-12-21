"""실제 DB와 디스코드를 건드리지 않고 화면 상태와 승인 버튼을 확인합니다."""

import os
import sys
import types
from pathlib import Path

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
for key in ("UPSTAGE_API_KEY", "TIMELY_API_KEY", "DATA_GO_KR_KEY", "YOUTUBE_API_KEY", "DISCORD_TOKEN", "DISCORD_ALERT_CHANNEL_ID"):
    os.environ.setdefault(key, "test-value")

calls = []
bridge = types.ModuleType("graph_ui_bridge")


def start_turn(thread_id, text):
    calls.append(("start", thread_id, text))
    if text == "두 요청":
        return {"pending": [{"name": "assistant_add_todo", "args": {"task": "할 일"}},
                            {"name": "discord_discord_send", "args": {"message": "안내"}}], "reply": None}
    if "추가" in text:
        return {"pending": [{"name": "assistant_add_todo", "args": {"date": "2026-12-22", "task": text}}], "reply": None}
    return {"pending": [], "reply": "이전 대화를 확인했어요."}


def resume_turn(thread_id, decisions):
    calls.append(("resume", thread_id, decisions))
    return {"pending": [], "reply": "결정을 처리했어요."}


bridge.start_turn = start_turn
bridge.resume_turn = resume_turn
sys.modules["graph_ui_bridge"] = bridge


def button(app, label):
    return next(item for item in app.button if item.label == label)


def run_test():
    app = AppTest.from_file(str(HERE / "streamlit_app.py"), default_timeout=30).run()
    assert not app.exception, app.exception
    first_thread = app.session_state["thread_id"]
    app.chat_input[0].set_value("할 일 추가").run()
    assert app.session_state["pending"][0]["name"] == "assistant_add_todo"
    assert len(app.chat_input) == 0
    assert len(calls) == 1 and calls[0][1] == first_thread
    app.run()
    assert len(calls) == 1, "화면이 다시 그려졌을 때 요청이 중복 실행됐습니다."
    button(app, "승인").click().run()
    assert calls[-1] == ("resume", first_thread, ["approve"])
    assert not app.session_state["pending"]
    assert app.session_state["messages"][-1]["content"] == "결정을 처리했어요."

    app.chat_input[0].set_value("다른 할 일 추가").run()
    button(app, "거절").click().run()
    assert calls[-1] == ("resume", first_thread, ["reject"])
    app.chat_input[0].set_value("방금 요청은?").run()
    assert calls[-1] == ("start", first_thread, "방금 요청은?")

    app.chat_input[0].set_value("두 요청").run()
    assert len(app.radio) == 2
    app.radio[0].set_value("승인")
    app.radio[1].set_value("거절")
    app.run()
    button(app, "선택한 결정 적용").click().run()
    assert calls[-1] == ("resume", first_thread, ["approve", "reject"])
    button(app, "새 대화").click().run()
    assert app.session_state["thread_id"] != first_thread
    assert app.session_state["messages"] == [] and not app.session_state["pending"]
    assert not app.exception, app.exception
    print("Streamlit 테스트 통과: 승인·거절·복수 요청·대화 유지·새 대화")


if __name__ == "__main__":
    run_test()

"""면접 롤플레잉 1단계: 분류기, 면접관 선택기와 자리 표시 노드."""

import os
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import dotenv_values
from langchain_core.messages import AIMessage
from langchain_typesafe import Choice, TypeSafeClassifier
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


HERE = Path(__file__).resolve().parent


def load_env() -> None:
    """과제 폴더부터 위로 올라가 저장소 최상단의 .env를 읽는다."""
    folders = [HERE, *HERE.parents]
    roots = [folder for folder in folders if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()]
    for key, value in dotenv_values((roots or folders)[0] / ".env").items():
        if value:
            os.environ[key] = value


load_env()

jev = TypeSafeClassifier(
    model="jev",
    api_key=os.getenv("TIMELY_API_KEY"),
    base_url="https://api.timelyrouter.ai",
)

INTENT_QUESTION = {
    "intent": Choice(
        instructions=(
            "취업 면접 롤플레잉 앱에서 사용자가 이번에 한 말의 유형은 무엇인가? "
            "면접관 선택 요청, 현재 질문에 대한 답변, 결과를 보여 달라는 요청, "
            "최종 결과에 대한 분석·답변 개선 논의, 면접 질문이나 결과와 무관한 "
            "가벼운 잡담을 구분한다. 앞 대화와 현재 면접 상태를 참고하되 말의 목적을 분류한다."
        ),
        criteria={
            "면접관 선택·변경": "기술·인성·압박 면접관을 고르거나, 이미 정한 면접관을 바꾸려는 말",
            "면접 답변": "현재 면접관이 한 질문에 대한 지원자의 답. 잘 모르겠다는 짧은 답도 포함",
            "결과 조회": "현재까지의 점수·채점 내용이나 완료된 결과 리포트를 보여 달라는 말",
            "결과 복기": "완료된 면접의 점수 이유를 묻거나 답변 개선 방향을 함께 의논하는 말",
            "잡담": "면접 질문이나 결과 복기 목적이 아닌 날씨 인사·감사 등 가벼운 대화",
        },
    )
}

INTERVIEWER_QUESTION = {
    "interviewer": Choice(
        instructions="지원자가 선택한 면접관은 누구인가?",
        criteria={
            "기술": "기술 지식과 문제 해결을 묻는 면접관",
            "인성": "경험, 협업 태도와 가치관을 묻는 면접관",
            "압박": "꼬리 질문과 반론으로 논리와 대응을 확인하는 면접관",
        },
    )
}


class InterviewState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    company: str
    job: str
    interviewer: str | None
    intent: str
    intent_probabilities: dict[str, float]
    interviewer_probabilities: dict[str, float]
    interviewer_selected_this_turn: bool
    current_question: str | None
    round: int
    scores: list[int]
    evaluations: list[dict[str, Any]]
    report: dict[str, Any] | None
    report_shown: bool


def classify_input(state: InterviewState) -> dict[str, Any]:
    """사용자 말을 다섯 유형 가운데 하나로 고르고 선택지별 확률도 보관한다."""
    messages = state.get("messages", [])
    last_message = messages[-1].content if messages else ""
    context = (
        f"회사: {state.get('company', '')}\n"
        f"직무: {state.get('job', '')}\n"
        f"선택한 면접관: {state.get('interviewer')}\n"
        f"현재 질문: {state.get('current_question')}\n"
        f"최종 결과를 보여 줬는가: {state.get('report_shown', False)}\n"
        f"이번 말: {last_message}"
    )
    result = jev.invoke({"state": context, "questions": INTENT_QUESTION})
    choice = result.choices["intent"]
    return {"intent": choice.choice, "intent_probabilities": choice.probabilities}


def route_by_intent(state: InterviewState) -> str:
    """고른 유형과 리포트 표시 여부에 따라 다음 노드를 반환한다."""
    if state.get("intent") == "면접 답변" and not state.get("interviewer"):
        return "select_interviewer"
    routes = {
        "면접관 선택·변경": "select_interviewer",
        "면접 답변": "grade_answer",
        "결과 조회": "show_report",
        "잡담": "chat_reply",
    }
    if state.get("intent") == "결과 복기":
        return "after_talk" if state.get("report_shown", False) else "show_report"
    return routes[state["intent"]]


def select_interviewer(state: InterviewState) -> dict[str, Any]:
    """세션에 면접관이 없을 때 Jev의 별도 Choice로 하나를 정한다."""
    if state.get("intent") == "면접 답변":
        return {
            "interviewer_selected_this_turn": False,
            "messages": [AIMessage("먼저 기술, 인성, 압박 면접관 가운데 하나를 골라 주세요. 이 세션은 면접관 선택 후 시작합니다.")],
        }
    if state.get("interviewer"):
        return {
            "interviewer_selected_this_turn": False,
            "messages": [AIMessage("이 세션의 면접관은 바꿀 수 없습니다. 다른 면접관은 새 세션에서 선택해 주세요.")],
        }
    last_message = state["messages"][-1].content
    result = jev.invoke(
        {"state": f"사용자의 면접관 선택 요청: {last_message}", "questions": INTERVIEWER_QUESTION}
    )
    choice = result.choices["interviewer"]
    return {
        "interviewer": choice.choice,
        "interviewer_probabilities": choice.probabilities,
        "interviewer_selected_this_turn": True,
        "messages": [AIMessage(f"{choice.choice} 면접관을 선택했어요. 다음 질문 노드로 이동합니다.")],
    }


def route_after_interviewer(state: InterviewState) -> str:
    """새 면접관을 선택한 경우 질문 자리 표시 노드로 보낸다."""
    return "ask_question" if state.get("interviewer_selected_this_turn") else END


def ask_question(state: InterviewState) -> dict[str, Any]:
    del state
    return {"messages": [AIMessage("[자리 표시] 회사·직무별 면접 질문은 2단계에서 구현합니다.")]}


def grade_answer(state: InterviewState) -> dict[str, Any]:
    del state
    return {"messages": [AIMessage("[자리 표시] 답변 채점은 2단계에서 구현합니다.")]}


def show_report(state: InterviewState) -> dict[str, Any]:
    del state
    return {"messages": [AIMessage("[자리 표시] 진행 현황과 결과 표시는 다음 단계에서 구현합니다.")]}


def after_talk(state: InterviewState) -> dict[str, Any]:
    del state
    return {"messages": [AIMessage("[자리 표시] 결과 복기는 다음 단계에서 구현합니다.")]}


def chat_reply(state: InterviewState) -> dict[str, Any]:
    del state
    return {"messages": [AIMessage("[자리 표시] 잡담 응답은 다음 단계에서 구현합니다.")]}


def build_graph():
    """분류·면접관 선택 및 나머지 유형의 자리 표시 노드를 연결한다."""
    builder = StateGraph(InterviewState)
    builder.add_node("classify_input", classify_input)
    builder.add_node("select_interviewer", select_interviewer)
    builder.add_node("ask_question", ask_question)
    builder.add_node("grade_answer", grade_answer)
    builder.add_node("show_report", show_report)
    builder.add_node("after_talk", after_talk)
    builder.add_node("chat_reply", chat_reply)

    builder.add_edge(START, "classify_input")
    builder.add_conditional_edges(
        "classify_input",
        route_by_intent,
        {
            "select_interviewer": "select_interviewer",
            "grade_answer": "grade_answer",
            "show_report": "show_report",
            "after_talk": "after_talk",
            "chat_reply": "chat_reply",
        },
    )
    builder.add_conditional_edges(
        "select_interviewer",
        route_after_interviewer,
        {"ask_question": "ask_question", END: END},
    )
    for node in ("ask_question", "grade_answer", "show_report", "after_talk", "chat_reply"):
        builder.add_edge(node, END)
    return builder.compile()

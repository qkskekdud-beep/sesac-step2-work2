"""면접 롤플레잉 1단계: 분류기, 면접관 선택기와 자리 표시 노드."""

import os
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from dotenv import dotenv_values
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage
from langchain_typesafe import Choice, TypeSafeClassifier
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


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
    asked_questions: list[str]
    asked_topics: list[str]
    round: int
    scores: list[int]
    evaluations: list[dict[str, Any]]
    report: dict[str, Any] | None
    report_shown: bool


class AnswerEvaluation(BaseModel):
    """Solar가 반환하는 한 답변의 구조화 채점 결과."""

    score: int = Field(ge=1, le=5, description="답변 점수. 1점에서 5점 사이의 정수")
    strengths: list[str] = Field(description="답변에서 확인한 구체적인 강점")
    improvements: list[str] = Field(description="답변을 바꾸기 위해 보완할 구체적인 점")


class InterviewQuestionDraft(BaseModel):
    """질문을 고유 주제에 배정한 뒤 실제로 내보낼 문장을 담는다."""

    topic: Literal[
        "concurrency_idempotency",
        "database_transactions",
        "api_design",
        "caching",
        "performance_scalability",
        "resilience_observability",
        "security_auth",
        "testing_quality",
    ] = Field(description="질문의 핵심 평가 주제. 앞에서 사용하지 않은 주제를 고른다")
    question: str = Field(description="면접관이 말할 한국어 질문 하나")


class InterviewReportDraft(BaseModel):
    """Solar가 반환하는 면접 강점, 약점과 다음 연습 항목."""

    strengths: list[str] = Field(description="다섯 라운드에서 확인한 강점")
    weaknesses: list[str] = Field(description="다섯 라운드에서 보완할 약점")
    next_practice: list[str] = Field(description="약점을 보완하는 구체적인 다음 연습")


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
    if state.get("intent") == "면접 답변" and state.get("round", 0) >= 5:
        return "after_talk"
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
    """회사·직무·면접관 관점과 이전 질문을 고려해 다음 질문 하나를 만든다."""
    company = state.get("company", "")
    job = state.get("job", "")
    interviewer = state.get("interviewer", "기술") or "기술"
    current_round = state.get("round", 0) + 1
    asked_questions = state.get("asked_questions", [])
    asked_topics = state.get("asked_topics", [])

    interviewer_focus = {
        "기술": "직무에 필요한 기술 지식, 문제 해결 과정, 설계 판단과 대안의 장단점을 확인합니다. 정확하고 분석적인 말투를 씁니다.",
        "인성": "지원자의 실제 경험, 본인이 한 행동, 협업 방식, 결과와 배움을 확인합니다. 존중하고 차분한 말투를 씁니다.",
        "압박": "지원자의 전제나 선택에 반론을 제기하고, 압박 상황에서도 근거를 들어 대응하는지 확인합니다. 단호하고 도전적인 말투를 쓰되 모욕하거나 위협하지 않습니다.",
    }.get(interviewer, "직무 관련 경험과 판단을 확인하는 면접관으로 질문합니다.")

    system_prompt = f"""[역할]
당신은 {company}의 {job} 지원자를 면접하는 {interviewer} 면접관입니다.
{interviewer_focus}

[배경]
현재 {current_round}/5 라운드입니다. 지원 회사는 {company}, 지원 직무는 {job}입니다.
이미 한 질문 전체:
{chr(10).join(f'- {question}' for question in asked_questions) if asked_questions else '- 아직 없습니다.'}

[규칙]
- 회사와 직무에 맞는 질문을 하되, 공개적으로 확인되지 않은 회사 내부 사실을 지어내지 않습니다.
- 이전 질문을 읽고 각각의 핵심 평가 주제를 먼저 파악한 뒤, 아직 묻지 않은 다른 역량을 고릅니다.
- 사례나 표현만 바꿔 핵심 주제를 반복하는 것도 중복입니다. 예를 들어 재고 차감 동시성 질문을 했다면 좌석 예약 동시성이나 멱등성 질문을 다시 하지 않습니다.
- 백엔드 면접 질문의 주제는 concurrency_idempotency, database_transactions, api_design, caching, performance_scalability, resilience_observability, security_auth, testing_quality 중 하나입니다.
- 이미 사용한 주제는 고르지 않습니다. 미사용 주제가 남아 있으면 다른 주제의 질문을 만듭니다.
- 면접관의 관점과 말투를 유지합니다.
- 한 번에 답변 가능한 질문 하나만 합니다.
- 해설, 평가, 답변 예시, 질문 후보 목록은 덧붙이지 않습니다.

[출력 형식]
반드시 구조화 형식의 `topic`과 `question`을 반환합니다. `question`은 면접관이 실제로 말할 한국어 질문 한 개입니다."""

    solar = ChatUpstage(model="solar-mini-4-5", temperature=0)
    question_model = solar.with_structured_output(InterviewQuestionDraft)
    draft = None
    available_topics = [
        "concurrency_idempotency",
        "database_transactions",
        "api_design",
        "caching",
        "performance_scalability",
        "resilience_observability",
        "security_auth",
        "testing_quality",
    ]
    for attempt in range(3):
        retry_note = ""
        if attempt:
            retry_note = (
                f"직전 생성 주제 {draft.topic}는 이미 사용한 것으로 판단되어 거절했습니다. "
                f"사용한 주제: {asked_topics}. 아래 미사용 주제 중 하나를 반드시 골라 새 질문을 만드세요: "
                f"{[topic for topic in available_topics if topic not in asked_topics]}."
            )
        draft = question_model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"{current_round}라운드 질문을 만들어 주세요.\n"
                        f"이미 사용한 주제: {asked_topics or '없음'}\n"
                        f"{retry_note}"
                    )
                ),
            ]
        )
        if draft.topic not in asked_topics:
            break
    else:
        raise ValueError("Solar가 이전 라운드와 다른 면접 질문 주제를 만들지 못했습니다.")

    question = draft.question.strip()
    if not question:
        raise ValueError("Solar가 면접 질문을 반환하지 않았습니다.")

    return {
        "current_question": question,
        "asked_questions": [*asked_questions, question],
        "asked_topics": [*asked_topics, draft.topic],
        "messages": [AIMessage(question)],
    }


def grade_answer(state: InterviewState) -> dict[str, Any]:
    """현재 질문에 대한 답을 Solar로 채점해 State와 대화에 기록한다."""
    messages = state.get("messages", [])
    answer_message = next(
        (message for message in reversed(messages) if isinstance(message, HumanMessage)),
        None,
    )
    if answer_message is None:
        raise ValueError("채점할 사용자 답변이 없습니다.")

    question = state.get("current_question") or ""
    answer = str(answer_message.content).strip()
    company = state.get("company", "")
    job = state.get("job", "")
    interviewer = state.get("interviewer", "기술") or "기술"
    round_number = state.get("round", 0) + 1
    interviewer_focus = {
        "기술": "기술적 정확성, 문제 해결 과정, 설계 판단과 대안 비교를 특히 평가합니다.",
        "인성": "구체적인 본인 행동, 협업, 결과, 배운 점을 특히 평가합니다.",
        "압박": "침착함, 반론에 대한 핵심 대응, 근거 있는 판단을 특히 평가합니다.",
    }.get(interviewer, "질문에 대한 관련성, 근거, 구체성을 평가합니다.")

    system_prompt = f"""당신은 {company}의 {job} 지원자를 평가하는 {interviewer} 면접관입니다.
평가 초점: {interviewer_focus}

공통 채점 기준:
1점: 질문과 거의 관련 없는 답변이거나 실질적인 답이 거의 없습니다.
2점: 일부 관련은 있지만 핵심 설명과 근거가 부족합니다.
3점: 핵심은 답했지만 구체성, 완성도 또는 직무 연결이 부족합니다.
4점: 구체적인 근거와 논리가 있고 직무에 잘 맞습니다.
5점: 매우 구체적이고 구조적이며 근거, 판단, 결과가 뛰어납니다.

답변 내용에 실제로 드러난 강점과 보완점을 평가합니다. 짧은 답변이나 "잘 모르겠습니다"도 정직한 답변으로 채점하되, 기술·경험 근거가 없으면 높은 점수를 주지 않습니다. 답변에 없는 내용을 지어내지 말고, 점수는 1~5 정수로 반환합니다."""
    user_prompt = (
        f"라운드: {round_number}/5\n"
        f"질문: {question}\n"
        f"지원자 답변: {answer}\n\n"
        "이 답변을 채점해 주세요."
    )

    solar = ChatUpstage(model="solar-mini-4-5", temperature=0)
    evaluation = solar.with_structured_output(AnswerEvaluation).invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    if not 1 <= evaluation.score <= 5:
        raise ValueError(f"채점 점수가 범위를 벗어났습니다: {evaluation.score}")

    evaluation_record = {
        "round": round_number,
        "question": question,
        "answer": answer,
        **evaluation.model_dump(),
    }
    score_text = (
        f"{round_number}라운드 채점: {evaluation.score}/5\n"
        f"잘한 점: {'; '.join(evaluation.strengths)}\n"
        f"고칠 점: {'; '.join(evaluation.improvements)}"
    )
    return {
        "round": round_number,
        "scores": [*state.get("scores", []), evaluation.score],
        "evaluations": [*state.get("evaluations", []), evaluation_record],
        "messages": [AIMessage(score_text)],
    }


def round_gate(state: InterviewState) -> dict[str, Any]:
    """채점 완료 후 조건 분기 노드까지 State를 전달한다."""
    return {}


def route_after_round(state: InterviewState) -> str:
    """다섯 답변을 채점했으면 결과 작성, 아니면 다음 질문으로 보낸다."""
    round_number = state.get("round", 0)
    if round_number != len(state.get("scores", [])) or round_number != len(state.get("evaluations", [])):
        raise ValueError("round, scores, evaluations의 완료 라운드 수가 서로 다릅니다.")
    return "write_report" if state.get("round", 0) >= 5 else "ask_question"


def write_report(state: InterviewState) -> dict[str, Any]:
    """다섯 라운드 평가를 바탕으로 Solar 구조화 결과 리포트를 작성한다."""
    evaluations = state.get("evaluations", [])[:5]
    scores = state.get("scores", [])[:5]
    if len(evaluations) != 5 or len(scores) != 5:
        raise ValueError("최종 리포트는 다섯 라운드의 평가와 점수가 있어야 합니다.")
    if state.get("round", 0) < 5:
        raise ValueError("다섯 라운드 채점 전에 최종 리포트를 작성할 수 없습니다.")

    system_prompt = f"""당신은 {state.get('company', '')}의 {state.get('job', '')} 기술 면접 결과를 종합하는 면접관입니다.
다섯 라운드의 질문, 지원자 답변, 점수, 잘한 점, 고칠 점만 근거로 리포트를 작성합니다.
강점과 약점은 라운드 평가에서 반복되거나 전체 결과에 중요한 점을 구체적으로 요약합니다.
다음 연습은 약점에 직접 대응하는 구체적이고 실행 가능한 행동으로 씁니다.
평가에 없는 성향이나 경험을 추측하지 않습니다. 총점은 계산하거나 출력하지 않습니다.
강점, 약점, 다음 연습은 각각 한국어 문자열 목록으로 반환합니다."""
    solar = ChatUpstage(model="solar-mini-4-5", temperature=0)
    draft = solar.with_structured_output(InterviewReportDraft).invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=(
                    f"회사: {state.get('company', '')}\n"
                    f"직무: {state.get('job', '')}\n"
                    f"면접관: {state.get('interviewer', '')}\n"
                    f"다섯 라운드 평가: {evaluations}"
                )
            ),
        ]
    )
    report = {
        "total_score": sum(scores),
        **draft.model_dump(),
    }
    return {"report": report}


def route_after_show_report(state: InterviewState) -> str:
    """최종 리포트를 방금 보여 줬으면 복기로 이어 간다."""
    return "after_talk" if state.get("report_shown", False) and state.get("report") else END


def show_report(state: InterviewState) -> dict[str, Any]:
    """이전 자리 표시 대신 진행 현황 또는 최종 리포트를 보여 준다."""
    report = state.get("report")
    evaluations = state.get("evaluations", [])
    if not report:
        lines = [f"면접 진행 현황: {state.get('round', 0)}/5 라운드"]
        if evaluations:
            for item in evaluations:
                lines.append(
                    f"{item['round']}라운드 {item['score']}/5 — "
                    f"잘한 점: {'; '.join(item['strengths'])} / "
                    f"고칠 점: {'; '.join(item['improvements'])}"
                )
        else:
            lines.append("아직 채점이 완료된 답변이 없습니다.")
        lines.append("최종 결과 리포트는 5라운드가 끝난 뒤 확인할 수 있습니다.")
        return {"messages": [AIMessage("\n".join(lines))]}

    lines = [
        f"면접 결과 리포트 — {state.get('company', '')} / {state.get('job', '')}",
        f"총점: {report['total_score']}/25",
        "강점:",
        *[f"- {item}" for item in report["strengths"]],
        "약점:",
        *[f"- {item}" for item in report["weaknesses"]],
        "다음에 연습할 것:",
        *[f"- {item}" for item in report["next_practice"]],
        "라운드별 채점:",
        *[
            f"- {item['round']}라운드 {item['score']}/5: 잘한 점 {'; '.join(item['strengths'])}; "
            f"고칠 점 {'; '.join(item['improvements'])}"
            for item in evaluations
        ],
    ]
    return {"report_shown": True, "messages": [AIMessage("\n".join(lines))]}


def after_talk(state: InterviewState) -> dict[str, Any]:
    del state
    return {"messages": [AIMessage("[자리 표시] 결과 복기는 다음 단계에서 구현합니다.")]}


def chat_reply(state: InterviewState) -> dict[str, Any]:
    del state
    return {"messages": [AIMessage("[자리 표시] 잡담 응답은 다음 단계에서 구현합니다.")]}


def build_graph(checkpointer: Any = None):
    """분류·면접관 선택 및 나머지 유형 노드를 연결하고 선택적으로 체크포인터를 단다."""
    builder = StateGraph(InterviewState)
    builder.add_node("classify_input", classify_input)
    builder.add_node("select_interviewer", select_interviewer)
    builder.add_node("ask_question", ask_question)
    builder.add_node("grade_answer", grade_answer)
    builder.add_node("round_gate", round_gate)
    builder.add_node("write_report", write_report)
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
    builder.add_edge("grade_answer", "round_gate")
    builder.add_conditional_edges(
        "round_gate",
        route_after_round,
        {"ask_question": "ask_question", "write_report": "write_report"},
    )
    builder.add_edge("write_report", "show_report")
    builder.add_conditional_edges(
        "show_report",
        route_after_show_report,
        {"after_talk": "after_talk", END: END},
    )
    for node in ("ask_question", "after_talk", "chat_reply"):
        builder.add_edge(node, END)
    return builder.compile(checkpointer=checkpointer)

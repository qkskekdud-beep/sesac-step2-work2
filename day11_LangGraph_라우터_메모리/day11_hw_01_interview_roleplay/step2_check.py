"""2단계 실제 면접관 질문과 Solar 채점 흐름을 실행해 결과를 저장한다."""

import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage

from interview_graph import build_graph


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"


def message_text(message: Any) -> dict[str, str]:
    """메시지 역할과 내용을 출력 가능한 형태로 바꾼다."""
    role = "사용자" if isinstance(message, HumanMessage) else "면접관"
    return {"역할": role, "내용": str(message.content)}


def run_turn(graph, state: dict[str, Any], utterance: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """한 사용자 입력을 실행해 방문 노드, 새 메시지, 라운드와 점수를 모은다."""
    state = {**state, "messages": [*state.get("messages", []), HumanMessage(utterance)]}
    visited_nodes: list[str] = []
    new_messages: list[Any] = [HumanMessage(utterance)]

    for update in graph.stream(state, stream_mode="updates"):
        for node_name, values in update.items():
            visited_nodes.append(node_name)
            for key, value in values.items():
                if key == "messages":
                    state[key] = [*state.get(key, []), *value]
                    new_messages.extend(value)
                else:
                    state[key] = value

    result = {
        "사용자_입력": utterance,
        "지난_노드": visited_nodes,
        "마지막_노드": visited_nodes[-1] if visited_nodes else None,
        "새로_생긴_메시지": [message_text(message) for message in new_messages],
        "State_라운드": state.get("round", 0),
        "State_점수": state.get("scores", []),
    }
    return state, result


def save_compiled_graph(graph) -> Path:
    """컴파일된 StateGraph의 실제 노드와 엣지를 Mermaid와 SVG로 저장한다."""
    OUTPUTS.mkdir(exist_ok=True)
    compiled = graph.get_graph()
    mermaid_path = OUTPUTS / "step2-compiled-graph.mmd"
    mermaid_path.write_text(compiled.draw_mermaid(), encoding="utf-8")

    positions = {
        "__start__": (610, 60),
        "classify_input": (610, 180),
        "select_interviewer": (155, 360),
        "grade_answer": (385, 360),
        "show_report": (615, 360),
        "after_talk": (845, 360),
        "chat_reply": (1075, 360),
        "ask_question": (155, 565),
        "__end__": (610, 760),
    }
    missing = set(compiled.nodes) - set(positions)
    if missing:
        raise ValueError(f"SVG layout missing compiled graph nodes: {sorted(missing)}")

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1230" height="850" viewBox="0 0 1230 850" role="img" aria-labelledby="title desc">',
        '<title id="title">2단계 컴파일 그래프</title>',
        '<desc id="desc">실제 컴파일된 입력 분류, 질문, 답변 채점 노드와 연결</desc>',
        '<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 Z" fill="#52647b"/></marker>',
        '<style>text{font-family:Arial,"Malgun Gothic",sans-serif;fill:#203047}.title{font-size:25px;font-weight:bold}.edge{stroke:#52647b;stroke-width:2;fill:none;marker-end:url(#arrow)}.cond{stroke-dasharray:6 4}.node{stroke:#4675a5;stroke-width:2;fill:#eff6ff}.term{stroke:#25364c;stroke-width:2;fill:#25364c}.label{font-size:17px;text-anchor:middle}.endlabel{font-size:18px;font-weight:bold;fill:white;text-anchor:middle}.legend{font-size:15px;fill:#52647b}</style></defs>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="35" y="42" class="title">2단계 컴파일 그래프 · 면접 질문과 채점</text>',
        '<text x="35" y="72" class="legend">실선: 일반 연결 · 점선: 분류 조건 분기</text>',
    ]
    for edge in compiled.edges:
        sx, sy = positions[edge.source]
        tx, ty = positions[edge.target]
        conditional = bool(getattr(edge, "conditional", False))
        style = "edge cond" if conditional else "edge"
        if abs(sx - tx) < 5:
            path = f"M {sx} {sy + 32} V {ty - 32}"
        else:
            mid_y = (sy + ty) / 2
            path = f"M {sx} {sy + 32} Q {sx} {mid_y} {tx} {ty - 32}"
        svg.append(f'<path class="{style}" d="{path}"/>')

    labels = {
        "__start__": "START",
        "classify_input": "classify_input",
        "select_interviewer": "select_interviewer",
        "grade_answer": "grade_answer",
        "show_report": "show_report",
        "after_talk": "after_talk",
        "chat_reply": "chat_reply",
        "ask_question": "ask_question",
        "__end__": "END",
    }
    for name in compiled.nodes:
        x, y = positions[name]
        if name in ("__start__", "__end__"):
            svg.append(f'<rect x="{x-78}" y="{y-28}" width="156" height="56" rx="28" class="term"/>')
            svg.append(f'<text x="{x}" y="{y+6}" class="endlabel">{labels[name]}</text>')
        else:
            svg.append(f'<rect x="{x-98}" y="{y-32}" width="196" height="64" rx="12" class="node"/>')
            svg.append(f'<text x="{x}" y="{y+6}" class="label">{escape(labels[name])}</text>')
    svg.append("</svg>")
    svg_path = OUTPUTS / "step2-compiled-graph.svg"
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    return svg_path


def main() -> None:
    graph = build_graph()
    initial_state: dict[str, Any] = {
        "company": "네이버",
        "job": "백엔드 개발자",
        "interviewer": None,
        "messages": [],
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
    state, selection_turn = run_turn(graph, initial_state, "기술 면접관으로 할게요")
    assert state.get("interviewer") == "기술", state.get("interviewer")
    assert state.get("current_question"), "면접관 선택 뒤 첫 질문이 생성되지 않았습니다."
    assert selection_turn["지난_노드"] == ["classify_input", "select_interviewer", "ask_question"]

    question = state["current_question"]
    sample_answer_response = ChatUpstage(model="solar-mini-4-5", temperature=0).invoke(
        [
            SystemMessage(
                content=(
                    "당신은 백엔드 개발자 지원자입니다. 아래 면접 질문에 직접 답하는 성의 있는 한국어 예시 답변을 작성하세요. "
                    "핵심 판단, 구체적인 구현 방법, 장단점이나 실패 대응, 검증 지표를 포함하고, 실제로 하지 않은 개인 경험을 지어내지 마세요. "
                    "답변만 출력하세요."
                )
            ),
            HumanMessage(content=question),
        ]
    )
    substantive_answer = str(sample_answer_response.content).strip()
    if not substantive_answer:
        raise ValueError("성의 있는 예시 답변을 만들지 못했습니다.")
    state, substantive_turn = run_turn(graph, state, substantive_answer)
    assert substantive_turn["지난_노드"] == ["classify_input", "grade_answer", "ask_question"]
    assert state.get("round") == 1, state.get("round")
    assert len(state.get("scores", [])) == 1, state.get("scores")

    state, unsure_turn = run_turn(graph, state, "잘 모르겠습니다")
    assert unsure_turn["지난_노드"] == ["classify_input", "grade_answer", "ask_question"]
    assert state.get("round") == 2, state.get("round")
    assert len(state.get("scores", [])) == 2, state.get("scores")
    assert len(state.get("asked_topics", [])) == len(set(state["asked_topics"])), state["asked_topics"]

    diagram_path = save_compiled_graph(graph)
    report = {
        "회사": state["company"],
        "직무": state["job"],
        "면접관": state["interviewer"],
        "최종_State_라운드": state["round"],
        "최종_State_점수": state["scores"],
        "턴별_결과": [selection_turn, substantive_turn, unsure_turn],
        "라운드별_채점": state["evaluations"],
        "질문_이력": state["asked_questions"],
        "질문_주제_이력": state["asked_topics"],
        "컴파일_SVG_구조도": str(diagram_path),
        "컴파일_Mermaid_구조도": str(OUTPUTS / "step2-compiled-graph.mmd"),
    }
    result_path = OUTPUTS / "step2-interview-check.json"
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n저장: {result_path}")
    print(f"컴파일 SVG 구조도 저장: {diagram_path}")
    print(f"컴파일 Mermaid 구조도 저장: {OUTPUTS / 'step2-compiled-graph.mmd'}")


if __name__ == "__main__":
    main()

"""3단계 라운드 분기와 최종 결과 리포트를 실제 모델로 확인한다."""

import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage

from interview_graph import build_graph


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"


def message_text(message: Any) -> dict[str, str]:
    """메시지 역할과 본문을 JSON 기록 형태로 바꾼다."""
    role = "사용자" if isinstance(message, HumanMessage) else "면접관"
    return {"역할": role, "내용": str(message.content)}


def run_turn(graph, state: dict[str, Any], utterance: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """사용자 입력을 한 번 실행하고 방문 노드와 State 변화를 기록한다."""
    state = {**state, "messages": [*state.get("messages", []), HumanMessage(utterance)]}
    visited_nodes: list[str] = []
    new_messages: list[Any] = [HumanMessage(utterance)]
    for update in graph.stream(state, stream_mode="updates"):
        for node_name, values in update.items():
            visited_nodes.append(node_name)
            if values is None:
                values = {}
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


def make_sample_answer(question: str) -> str:
    """생성된 질문에 직접 답하는 성의 있는 검증용 답변을 만든다."""
    model = ChatUpstage(model="solar-mini-4-5", temperature=0)
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "당신은 백엔드 개발자 지원자입니다. 질문의 요점에 직접 답하는 성의 있는 한국어 답변을 작성하세요. "
                    "판단 근거, 구체적인 실행 방법과 검증 방법을 포함하고, 실제로 하지 않은 개인 경험은 지어내지 마세요. "
                    "답변만 출력하세요."
                )
            ),
            HumanMessage(content=question),
        ]
    )
    answer = str(response.content).strip()
    if not answer:
        raise ValueError("검증용 답변이 비어 있습니다.")
    return answer


def save_compiled_graph(graph) -> tuple[Path, Path]:
    """컴파일된 StateGraph를 Mermaid와 SVG로 저장한다."""
    OUTPUTS.mkdir(exist_ok=True)
    compiled = graph.get_graph()
    mermaid_path = OUTPUTS / "step3-compiled-graph.mmd"
    mermaid_path.write_text(compiled.draw_mermaid(), encoding="utf-8")
    positions = {
        "__start__": (680, 60),
        "classify_input": (680, 165),
        "select_interviewer": (145, 345),
        "grade_answer": (390, 345),
        "show_report": (700, 735),
        "after_talk": (980, 735),
        "chat_reply": (1180, 345),
        "round_gate": (390, 520),
        "write_report": (560, 590),
        "ask_question": (145, 735),
        "__end__": (1230, 735),
    }
    missing = set(compiled.nodes) - set(positions)
    if missing:
        raise ValueError(f"SVG 위치가 없는 컴파일 노드: {sorted(missing)}")

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1380" height="820" viewBox="0 0 1380 820" role="img" aria-labelledby="title desc">',
        '<title id="title">3단계 컴파일 그래프</title>',
        '<desc id="desc">다섯 라운드 채점 뒤 다음 질문 또는 결과 리포트로 분기하는 그래프</desc>',
        '<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 Z" fill="#52647b"/></marker>',
        '<style>text{font-family:Arial,"Malgun Gothic",sans-serif;fill:#203047}.title{font-size:25px;font-weight:bold}.edge{stroke:#52647b;stroke-width:2;fill:none;marker-end:url(#arrow)}.cond{stroke-dasharray:6 4}.node{stroke:#4675a5;stroke-width:2;fill:#eff6ff}.term{stroke:#25364c;stroke-width:2;fill:#25364c}.label{font-size:16px;text-anchor:middle}.endlabel{font-size:18px;font-weight:bold;fill:white;text-anchor:middle}.legend{font-size:15px;fill:#52647b}</style></defs>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="35" y="42" class="title">3단계 컴파일 그래프 · 5라운드 분기와 결과 리포트</text>',
        '<text x="35" y="72" class="legend">실선: 일반 연결 · 점선: 분류 또는 라운드 조건 분기</text>',
    ]
    for edge in compiled.edges:
        sx, sy = positions[edge.source]
        tx, ty = positions[edge.target]
        style = "edge cond" if bool(getattr(edge, "conditional", False)) else "edge"
        if abs(sx - tx) < 5:
            path = f"M {sx} {sy + 32} V {ty - 32}"
        elif abs(sy - ty) < 5:
            start_x = sx + 100 if tx > sx else sx - 100
            end_x = tx - 100 if tx > sx else tx + 100
            if edge.source == "show_report" and edge.target == "after_talk":
                path = f"M {start_x} {sy} Q {(start_x + end_x) / 2} {sy + 48} {end_x} {ty}"
            elif edge.source == "show_report" and edge.target == "__end__":
                path = f"M {start_x} {sy} Q {(start_x + end_x) / 2} {sy - 48} {end_x} {ty}"
            else:
                path = f"M {start_x} {sy} H {end_x}"
        else:
            mid_y = (sy + ty) / 2
            path = f"M {sx} {sy + 32} Q {sx} {mid_y} {tx} {ty - 32}"
        svg.append(f'<path class="{style}" d="{path}"/>')

    labels = {
        "__start__": "START",
        "classify_input": "classify_input",
        "select_interviewer": "select_interviewer",
        "grade_answer": "grade_answer",
        "round_gate": "round_gate",
        "write_report": "write_report",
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
            svg.append(f'<rect x="{x-100}" y="{y-32}" width="200" height="64" rx="12" class="node"/>')
            svg.append(f'<text x="{x}" y="{y+6}" class="label">{escape(labels[name])}</text>')
    svg.append("</svg>")
    svg_path = OUTPUTS / "step3-compiled-graph.svg"
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    return svg_path, mermaid_path


def main() -> None:
    graph = build_graph()
    state: dict[str, Any] = {
        "company": "네이버",
        "job": "백엔드 개발자",
        "interviewer": None,
        "messages": [],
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

    state, selection = run_turn(graph, state, "기술 면접관으로 할게요")
    assert state.get("interviewer") == "기술"
    assert selection["지난_노드"] == ["classify_input", "select_interviewer", "ask_question"]
    turns = [selection]
    state_after_two_answers: dict[str, Any] | None = None

    for round_number in range(1, 6):
        answer = make_sample_answer(state["current_question"])
        state, turn = run_turn(graph, state, answer)
        turns.append(turn)
        if round_number < 5:
            expected_nodes = ["classify_input", "grade_answer", "round_gate", "ask_question"]
        else:
            expected_nodes = [
                "classify_input",
                "grade_answer",
                "round_gate",
                "write_report",
                "show_report",
                "after_talk",
            ]
        assert turn["지난_노드"] == expected_nodes, turn["지난_노드"]
        assert state.get("round") == round_number, state.get("round")
        assert len(state.get("scores", [])) == round_number
        assert len(state.get("evaluations", [])) == round_number
        if round_number == 2:
            state_after_two_answers = dict(state)

    assert state.get("report_shown") is True
    assert state.get("report", {}).get("total_score") == sum(state["scores"])
    assert len(state.get("report", {}).get("strengths", [])) > 0
    assert len(state.get("report", {}).get("weaknesses", [])) > 0
    assert len(state.get("report", {}).get("next_practice", [])) > 0

    if state_after_two_answers is None:
        raise AssertionError("진행 중 결과 조회용 2라운드 상태가 없습니다.")
    progress_state, progress_lookup = run_turn(graph, state_after_two_answers, "결과 보여 줘")
    assert progress_lookup["지난_노드"] == ["classify_input", "show_report"]
    assert progress_state["round"] == state_after_two_answers["round"] == 2
    assert progress_state["scores"] == state_after_two_answers["scores"]

    change_state, interviewer_change = run_turn(
        graph, state_after_two_answers, "인성 면접관으로 바꿔줘"
    )
    assert interviewer_change["지난_노드"] == ["classify_input", "select_interviewer"]
    assert change_state["interviewer"] == "기술"
    assert change_state["round"] == state_after_two_answers["round"]
    assert change_state["scores"] == state_after_two_answers["scores"]

    completed_state, extra_answer = run_turn(graph, state, "추가 답변을 덧붙이고 싶어요")
    assert extra_answer["지난_노드"] == ["classify_input", "after_talk"]
    assert completed_state["round"] == 5
    assert completed_state["scores"] == state["scores"]

    svg_path, mermaid_path = save_compiled_graph(graph)
    result = {
        "회사": state["company"],
        "직무": state["job"],
        "면접관": state["interviewer"],
        "완주_라운드": state["round"],
        "점수": state["scores"],
        "총점_코드계산": sum(state["scores"]),
        "최종_리포트": state["report"],
        "다섯_라운드_턴": turns,
        "진행_중_결과_조회": progress_lookup,
        "면접관_변경_요청": interviewer_change,
        "완료_후_추가_답변": extra_answer,
        "컴파일_SVG": str(svg_path),
        "컴파일_Mermaid": str(mermaid_path),
    }
    result_path = OUTPUTS / "step3-flow-check.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "완주_라운드": result["완주_라운드"],
        "점수": result["점수"],
        "총점_코드계산": result["총점_코드계산"],
        "라운드별_마지막_노드": [turn["마지막_노드"] for turn in turns[1:]],
        "진행_중_조회_라운드": progress_lookup["State_라운드"],
        "면접관_변경_후": change_state["interviewer"],
        "완료_후_추가_답변_라운드": completed_state["round"],
        "최종_리포트_필드": list(state["report"]),
    }
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    print(f"\n저장: {result_path}")
    print(f"컴파일 SVG 저장: {svg_path}")
    print(f"컴파일 Mermaid 저장: {mermaid_path}")


if __name__ == "__main__":
    main()

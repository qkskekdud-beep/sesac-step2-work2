"""다섯 말 유형과 면접관 선택 노드를 확인하고 컴파일된 그래프 자료를 저장한다."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

from langchain_core.messages import AIMessage, HumanMessage

from interview_graph import build_graph


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"
COMPANY = "네이버"
JOB = "백엔드 개발자"
CASES = [
    {
        "utterance": "압박 면접으로 할래",
        "expected": "면접관 선택·변경",
        "interviewer": None,
        "round": 0,
        "report_shown": False,
    },
    {
        "utterance": "잘 모르겠습니다",
        "expected": "면접 답변",
        "interviewer": "압박",
        "current_question": "캐시를 적용해 응답 속도를 개선한 경험을 말해 주세요.",
        "round": 1,
        "report_shown": False,
    },
    {
        "utterance": "잘 모르겠습니다",
        "expected": "면접 답변",
        "interviewer": None,
        "current_question": "캐시를 적용해 응답 속도를 개선한 경험을 말해 주세요.",
        "round": 0,
        "report_shown": False,
    },
    {
        "utterance": "결과 보여 줘",
        "expected": "결과 조회",
        "interviewer": "압박",
        "round": 2,
        "report_shown": False,
    },
    {
        "utterance": "내 3라운드 답변에서 구체적으로 고칠 점과 더 나은 예시를 설명해 줘",
        "expected": "결과 복기",
        "interviewer": "압박",
        "round": 5,
        "report_shown": True,
        "report": {"ready": True},
    },
    {
        "utterance": "오늘 날씨 어때",
        "expected": "잡담",
        "interviewer": "압박",
        "round": 2,
        "report_shown": False,
    },
]


def run_case(graph, case):
    """한 입력을 그래프에 보내고 경로와 최종 State를 모은다."""
    initial = {
        "company": COMPANY,
        "job": JOB,
        "interviewer": case["interviewer"],
        "intent": "",
        "messages": [HumanMessage(case["utterance"])],
        "current_question": case.get("current_question"),
        "round": case["round"],
        "scores": [],
        "evaluations": [],
        "report": case.get("report"),
        "report_shown": case["report_shown"],
        "interviewer_selected_this_turn": False,
    }
    final_state = dict(initial)
    visited = []
    for update in graph.stream(initial, stream_mode="updates"):
        for node_name, values in update.items():
            visited.append(node_name)
            for key, value in values.items():
                if key == "messages":
                    final_state[key] = [*final_state.get(key, []), *value]
                else:
                    final_state[key] = value

    assert final_state["intent"] == case["expected"], (
        f"{case['utterance']}: expected {case['expected']}, got {final_state['intent']}"
    )
    return {
        "회사": final_state["company"],
        "직무": final_state["job"],
        "입력": case["utterance"],
        "고른_유형": final_state["intent"],
        "Jev_확률": final_state["intent_probabilities"],
        "지난_노드": visited,
        "State_면접관": final_state.get("interviewer"),
        "마지막_응답": final_state["messages"][-1].content,
    }


def save_diagram(graph, outputs):
    """컴파일된 Graph의 실제 노드와 엣지를 Mermaid와 SVG로 저장한다."""
    view = graph.get_graph()
    mermaid = view.draw_mermaid()
    (outputs / "step1-compiled-graph.mmd").write_text(mermaid, encoding="utf-8")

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
    missing = set(view.nodes) - set(positions)
    if missing:
        raise ValueError(f"SVG layout missing compiled graph nodes: {sorted(missing)}")

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1230" height="850" viewBox="0 0 1230 850" role="img" aria-labelledby="title desc">',
        '<title id="title">1단계 컴파일 그래프</title>',
        '<desc id="desc">LangGraph가 컴파일한 분류, 면접관 선택, 다섯 유형 분기와 자리 표시 노드</desc>',
        '<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9 Z" fill="#52647b"/></marker>',
        '<style>text{font-family:Arial,"Malgun Gothic",sans-serif;fill:#203047}.title{font-size:25px;font-weight:bold}.edge{stroke:#52647b;stroke-width:2;fill:none;marker-end:url(#arrow)}.cond{stroke-dasharray:6 4}.node{stroke:#4675a5;stroke-width:2;fill:#eff6ff}.stub{stroke:#36846c;stroke-width:2;fill:#edf8f4}.term{stroke:#25364c;stroke-width:2;fill:#25364c}.label{font-size:17px;text-anchor:middle}.endlabel{font-size:18px;font-weight:bold;fill:white;text-anchor:middle}.legend{font-size:15px;fill:#52647b}</style></defs>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="35" y="42" class="title">1단계 컴파일 그래프 · 네이버 백엔드 면접</text>',
        '<text x="35" y="72" class="legend">실선: 일반 연결 · 점선: 조건 분기 · 초록 노드: 이후 단계 자리 표시</text>',
    ]

    node_names = set(view.nodes)
    for edge in view.edges:
        source, target = edge.source, edge.target
        sx, sy = positions[source]
        tx, ty = positions[target]
        conditional = bool(getattr(edge, "conditional", False))
        style = "edge cond" if conditional else "edge"
        if abs(sx - tx) < 5:
            path = f"M {sx} {sy + 28} V {ty - 28}"
        else:
            mid_y = (sy + ty) / 2
            path = f"M {sx} {sy + 28} Q {sx} {mid_y} {tx} {ty - 28}"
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
    for name in node_names:
        x, y = positions[name]
        if name in ("__start__", "__end__"):
            svg.append(f'<rect x="{x-78}" y="{y-28}" width="156" height="56" rx="28" class="term"/>')
            svg.append(f'<text x="{x}" y="{y+6}" class="endlabel">{labels[name]}</text>')
        else:
            style = "node" if name in ("classify_input", "select_interviewer") else "stub"
            svg.append(f'<rect x="{x-98}" y="{y-32}" width="196" height="64" rx="12" class="{style}"/>')
            svg.append(f'<text x="{x}" y="{y+6}" class="label">{escape(labels[name])}</text>')
    svg.append("</svg>")
    (outputs / "step1-compiled-graph.svg").write_text("\n".join(svg), encoding="utf-8")


def main():
    OUTPUTS.mkdir(exist_ok=True)
    graph = build_graph()
    results = [run_case(graph, case) for case in CASES]
    save_diagram(graph, OUTPUTS)
    result_path = OUTPUTS / "step1-router-check.json"
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=True, indent=2))
    print(f"\n저장: {result_path}")
    print(f"그래프 그림 저장: {OUTPUTS / 'step1-compiled-graph.svg'}")


if __name__ == "__main__":
    main()

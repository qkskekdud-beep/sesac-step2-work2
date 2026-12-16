"""Run the six-metric DeepEval baseline for the reviewed movie goldens."""

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
DAY09_DIR = HERE.parent
if str(DAY09_DIR) not in sys.path:
    sys.path.insert(0, str(DAY09_DIR))

from eval_tools import METRIC_NAMES, SolarJudge, run_goldens, six_metrics  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from movie_rag import answer_movie_question_with_context  # noqa: E402


GOLDEN_PATH = HERE / "outputs" / "golden_set.jsonl"
RESPONSE_CACHE_PATH = HERE / "outputs" / "baseline_rag_responses.jsonl"
SCORES_PATH = HERE / "outputs" / "baseline_scores.csv"
SUMMARY_PATH = HERE / "outputs" / "baseline_summary.json"
MAX_CONCURRENT_JUDGES = 3
GENERATION_METRICS = ("Faithfulness", "Answer Relevancy", "Answer Correctness")
RETRIEVAL_METRICS = ("Context Precision", "Context Recall", "Context Relevancy")


def _load_goldens() -> list[dict[str, Any]]:
    with GOLDEN_PATH.open(encoding="utf-8") as golden_file:
        goldens = [json.loads(line) for line in golden_file if line.strip()]
    for index, golden in enumerate(goldens, start=1):
        golden["id"] = index
        golden["in_doc"] = golden.get("source_movie_id") is not None
    return goldens


def _read_response_cache() -> dict[int, dict[str, Any]]:
    if not RESPONSE_CACHE_PATH.exists():
        return {}
    with RESPONSE_CACHE_PATH.open(encoding="utf-8") as cache_file:
        return {
            int(record["id"]): record
            for line in cache_file
            if line.strip()
            for record in [json.loads(line)]
        }


def _write_response_cache(records: list[dict[str, Any]]) -> None:
    with RESPONSE_CACHE_PATH.open("w", encoding="utf-8", newline="\n") as cache_file:
        for record in records:
            cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def _collect_rag_responses(
    goldens: list[dict[str, Any]],
) -> tuple[list[str], list[list[Any]]]:
    cached = _read_response_cache()
    answers: list[str] = []
    documents_by_case: list[list[Any]] = []

    for golden in goldens:
        case_id = golden["id"]
        cached_record = cached.get(case_id)
        if cached_record and cached_record.get("input") == golden["input"]:
            answer = cached_record["actual_output"]
            retrieved_documents = cached_record["retrieved_documents"]
        else:
            for wait in (0, 5, 10, 20, 40):
                try:
                    answer, documents = answer_movie_question_with_context(golden["input"], k=3)
                    break
                except Exception as error:
                    rate_limited = "RateLimit" in type(error).__name__ or "429" in str(error)
                    if not rate_limited or wait == 40:
                        raise
                    time.sleep(wait)
            retrieved_documents = [
                {"page_content": document.page_content, "metadata": document.metadata}
                for document in documents
            ]
            cached_record = {
                "id": case_id,
                "input": golden["input"],
                "actual_output": str(answer),
                "retrieved_documents": retrieved_documents,
            }
            cached[case_id] = cached_record
            _write_response_cache([cached[key] for key in sorted(cached)])

        answers.append(str(answer))
        documents_by_case.append(
            [
                Document(page_content=item["page_content"], metadata=item["metadata"])
                for item in retrieved_documents
            ]
        )
        print(f"RAG 답변 수집: {case_id}/{len(goldens)}")

    return answers, documents_by_case


def _json_number(value: Any) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def _build_scored_rows(
    score_table: pd.DataFrame,
    goldens: list[dict[str, Any]],
    answers: list[str],
    documents_by_case: list[list[Any]],
) -> pd.DataFrame:
    case_by_id = {golden["id"]: (golden, answers[index], documents_by_case[index])
                  for index, golden in enumerate(goldens)}
    output_rows = []
    for score in score_table.to_dict(orient="records"):
        case_id = int(score["문항"])
        golden, answer, documents = case_by_id[case_id]
        output_rows.append(
            {
                "id": case_id,
                "question_type": golden["question_type"],
                "source_movie_id": golden["source_movie_id"],
                "source_movie_title": golden["source_movie_title"],
                "question": golden["input"],
                "expected_output": golden["expected_output"],
                "actual_output": answer,
                "retrieved_movies": json.dumps(
                    [document.metadata.get("title") for document in documents],
                    ensure_ascii=False,
                ),
                "metric": score["지표"],
                "score": _json_number(score["점수"]),
                "passed": score["통과"],
                "reason": score["이유"],
            }
        )
    return pd.DataFrame(output_rows)


def _case_details(
    golden: dict[str, Any], answer: str, documents: list[Any], rows: pd.DataFrame
) -> dict[str, Any]:
    item_scores = rows[rows["id"] == golden["id"]].dropna(subset=["score"])
    weakest = item_scores.sort_values("score").iloc[0] if not item_scores.empty else None
    return {
        "id": golden["id"],
        "question_type": golden["question_type"],
        "question": golden["input"],
        "expected_output": golden["expected_output"],
        "actual_output": answer,
        "retrieved_movies": [document.metadata.get("title") for document in documents],
        "mean_score": _json_number(item_scores["score"].mean()) if not item_scores.empty else None,
        "scored_metrics": len(item_scores),
        "lowest_metric": weakest["metric"] if weakest is not None else None,
        "lowest_metric_score": _json_number(weakest["score"]) if weakest is not None else None,
        "reason": weakest["reason"] if weakest is not None else "점수를 받은 지표가 없습니다.",
    }


def _summarize(
    rows: pd.DataFrame,
    goldens: list[dict[str, Any]],
    answers: list[str],
    documents_by_case: list[list[Any]],
) -> dict[str, Any]:
    metric_means = {
        metric: _json_number(rows.loc[rows["metric"] == metric, "score"].mean())
        for metric in METRIC_NAMES
    }
    type_means = {}
    for question_type, group in rows.groupby("question_type", sort=False):
        type_means[question_type] = {
            "mean_score": _json_number(group["score"].mean()),
            "scored_metrics": int(group["score"].count()),
        }

    generation_values = rows.loc[rows["metric"].isin(GENERATION_METRICS), "score"]
    retrieval_values = rows.loc[rows["metric"].isin(RETRIEVAL_METRICS), "score"]
    comparable_cases = []
    for index, golden in enumerate(goldens):
        if golden["in_doc"]:
            comparable_cases.append(
                _case_details(golden, answers[index], documents_by_case[index], rows)
            )
    lowest_cases = sorted(
        comparable_cases,
        key=lambda item: item["mean_score"] if item["mean_score"] is not None else 2.0,
    )[:3]
    return {
        "golden_count": len(goldens),
        "document_in_count": sum(golden["in_doc"] for golden in goldens),
        "document_out_count": sum(not golden["in_doc"] for golden in goldens),
        "metric_averages": metric_means,
        "question_type_averages": type_means,
        "generation_average": _json_number(generation_values.mean()),
        "retrieval_average": _json_number(retrieval_values.mean()),
        "lowest_three_in_document_cases": lowest_cases,
        "note": "문서 밖 질문은 Answer Correctness만 평가했으며, 유형별 평균에는 해당 유형에서 실행한 지표 점수만 포함했습니다.",
    }


def _print_summary(summary: dict[str, Any]) -> None:
    print("\n지표별 평균")
    for metric, average in summary["metric_averages"].items():
        print(f"- {metric}: {average}")
    print("\n질문 유형별 평균")
    for question_type, values in summary["question_type_averages"].items():
        print(f"- {question_type}: {values['mean_score']} ({values['scored_metrics']}개 판정)")
    print(f"\n생성 지표 평균: {summary['generation_average']}")
    print(f"검색 지표 평균: {summary['retrieval_average']}")
    print("\n점수가 낮은 문서 내 질문 3개")
    for item in summary["lowest_three_in_document_cases"]:
        print(f"\n{item['id']}. [{item['question_type']}] 평균={item['mean_score']}")
        print(f"질문: {item['question']}")
        print(f"정답: {item['expected_output']}")
        print(f"실제 답: {item['actual_output']}")
        print(f"검색된 영화: {', '.join(item['retrieved_movies'])}")
        print(f"최저 지표: {item['lowest_metric']} ({item['lowest_metric_score']})")
        print(f"판정 이유: {item['reason']}")


def run_baseline_evaluation() -> None:
    goldens = _load_goldens()
    answers, documents_by_case = _collect_rag_responses(goldens)
    metrics = six_metrics(judge=SolarJudge())
    metric_rows = run_goldens(
        goldens,
        answers,
        documents_by_case,
        metrics,
        max_concurrent=MAX_CONCURRENT_JUDGES,
    )
    scored_rows = _build_scored_rows(metric_rows, goldens, answers, documents_by_case)
    summary = _summarize(scored_rows, goldens, answers, documents_by_case)

    scored_rows.to_csv(SCORES_PATH, index=False, encoding="utf-8-sig")
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _print_summary(summary)
    print(f"\n문항별 점수 저장: {SCORES_PATH}")
    print(f"평균 및 요약 저장: {SUMMARY_PATH}")


if __name__ == "__main__":
    run_baseline_evaluation()

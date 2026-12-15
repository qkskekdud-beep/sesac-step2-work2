"""Score the cached movie baseline with the project's Jev six-metric setup."""

import json

from evaluate_baseline import (
    HERE,
    _build_scored_rows,
    _collect_rag_responses,
    _load_goldens,
    _print_summary,
    _summarize,
)
from jev_tools import jev_check


SCORES_PATH = HERE / "outputs" / "baseline_jev_scores.csv"
SUMMARY_PATH = HERE / "outputs" / "baseline_jev_summary.json"


def run_baseline_jev_evaluation() -> None:
    goldens = _load_goldens()
    answers, documents_by_case = _collect_rag_responses(goldens)
    metric_rows = jev_check(goldens, answers, documents_by_case)
    scored_rows = _build_scored_rows(metric_rows, goldens, answers, documents_by_case)
    summary = _summarize(scored_rows, goldens, answers, documents_by_case)
    summary["evaluation_method"] = "Jev via DeepEval system_one and JevEval"

    scored_rows.to_csv(SCORES_PATH, index=False, encoding="utf-8-sig")
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _print_summary(summary)
    print(f"\n문항별 Jev 점수 저장: {SCORES_PATH}")
    print(f"평균 및 요약 저장: {SUMMARY_PATH}")


if __name__ == "__main__":
    run_baseline_jev_evaluation()

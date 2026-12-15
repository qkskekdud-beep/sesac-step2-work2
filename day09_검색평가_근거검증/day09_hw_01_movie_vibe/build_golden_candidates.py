"""Generate reviewable, source-tracked movie golden candidates."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import StylingConfig
from dotenv import dotenv_values
from langchain_core.documents import Document
from langchain_upstage import ChatUpstage
from pydantic import BaseModel

from documents import load_movie_documents
from movie_rag import NO_ANSWER


HERE = Path(__file__).resolve().parent
OUTPUT_PATH = HERE / "outputs" / "golden_candidates.jsonl"
PROGRESS_PATH = HERE / "outputs" / ".golden_candidates_progress.jsonl"
CANDIDATES_PER_TYPE = 8
CONTEXTS_PER_BATCH = 8
MAX_CONCURRENT_GENERATIONS = 1

QUESTION_TYPES = (
    ("줄거리", "영화의 한국어 줄거리에서 답을 찾을 수 있는 질문"),
    ("장르", "영화 장르를 묻는 질문"),
    ("개봉일", "영화의 개봉일을 묻는 질문"),
    ("상영 시간", "영화의 상영 시간을 묻는 질문"),
    ("감독", "영화의 감독을 묻는 질문"),
    ("출연진", "영화의 출연진을 묻는 질문"),
    ("평점", "영화의 평점이나 투표 수를 묻는 질문"),
    ("원어·원제", "영화의 원어 코드나 원제를 묻는 질문"),
    ("조건 검색", "장르, 개봉일, 상영 시간 등 문서의 조건을 함께 사용해 영화를 찾는 질문"),
)


def load_environment() -> None:
    """Load ancestor .env files by this file's location without printing values."""
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value


class UpstageDeepEvalLLM(DeepEvalBaseLLM):
    """Expose the project's Upstage chat model through DeepEval's LLM interface."""

    def __init__(self) -> None:
        load_environment()
        self.chat_model = ChatUpstage(
            model="solar-mini-4-5",
            base_url="https://api.upstage.ai/v1",
        )

    def load_model(self) -> ChatUpstage:
        return self.chat_model

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        model = self.load_model()
        if schema is not None:
            return model.with_structured_output(schema).invoke(prompt)
        response = model.invoke(prompt)
        return response.content

    async def a_generate(
        self, prompt: str, schema: type[BaseModel] | None = None
    ) -> Any:
        model = self.load_model()
        if schema is not None:
            response = await model.with_structured_output(schema).ainvoke(prompt)
            return response
        response = await model.ainvoke(prompt)
        return response.content

    def get_model_name(self) -> str:
        return "solar-mini-4-5"


def _make_synthesizer(question_type: str, description: str) -> Synthesizer:
    styling = StylingConfig(
        scenario="사용자가 2026년 개봉 영화 정보를 한국어로 묻는 영화 질문 도우미",
        task=(
            f"주어진 영화 문서만 근거로 답할 수 있는 '{question_type}' 유형의 질문과 "
            f"정답 후보를 만든다. {description}. 문서에 없는 사실을 묻거나 답을 추측하지 않는다."
        ),
        input_format="사용자가 영화 도우미에게 자연스럽게 묻는 한국어 질문 한 문장",
        expected_output_format=(
            "제공된 영화 문서에 적힌 사실만 사용하는 간결한 한국어 정답. "
            "사람 이름은 문서에 저장된 표기를 사용한다."
        ),
    )
    return Synthesizer(
        model=UpstageDeepEvalLLM(),
        async_mode=True,
        max_concurrent=MAX_CONCURRENT_GENERATIONS,
        styling_config=styling,
    )


def _source_label(document: Document) -> str:
    return f"movie:{document.metadata['id']}"


def _golden_source_label(golden: Any) -> str | None:
    source_file = getattr(golden, "source_file", None)
    if source_file:
        return str(source_file)
    metadata = getattr(golden, "additional_metadata", None) or {}
    source = metadata.get("source_file") or metadata.get("source")
    return str(source) if source else None


def _golden_context(golden: Any) -> list[str] | None:
    context = getattr(golden, "context", None)
    if not context:
        return None
    if isinstance(context, str):
        return [context]
    return [str(item) for item in context]


def _candidate_rows_for_type(
    documents: list[Document],
    type_index: int,
    question_type: str,
    description: str,
    target_count: int,
    existing_questions: set[str],
) -> list[dict[str, Any]]:
    synthesizer = _make_synthesizer(question_type, description)
    source_lookup = {_source_label(document): document for document in documents}
    start = (type_index * CANDIDATES_PER_TYPE) % len(documents)
    ordered_documents = documents[start:] + documents[:start]
    rows: list[dict[str, Any]] = []
    seen_questions = set(existing_questions)

    for batch_start in range(0, len(ordered_documents), CONTEXTS_PER_BATCH):
        if len(rows) >= target_count:
            break
        batch = ordered_documents[batch_start : batch_start + CONTEXTS_PER_BATCH]
        contexts = [[document.page_content] for document in batch]
        source_files = [_source_label(document) for document in batch]
        goldens = synthesizer.generate_goldens_from_contexts(
            contexts=contexts,
            include_expected_output=True,
            max_goldens_per_context=1,
            source_files=source_files,
        )

        for golden in goldens:
            input_text = str(getattr(golden, "input", "") or "").strip()
            expected_output = str(getattr(golden, "expected_output", "") or "").strip()
            source_label = _golden_source_label(golden)
            document = source_lookup.get(source_label or "")
            if not input_text or not expected_output or document is None:
                continue

            normalized_question = " ".join(input_text.split()).casefold()
            if normalized_question in seen_questions:
                continue
            seen_questions.add(normalized_question)

            rows.append(
                {
                    "input": input_text,
                    "expected_output": expected_output,
                    "question_type": question_type,
                    "source_movie_id": document.metadata["id"],
                    "source_movie_title": document.metadata["title"],
                    "context": _golden_context(golden) or [document.page_content],
                    "review_status": "검수 전",
                }
            )
            if len(rows) >= target_count:
                break

    return rows


def _document_out_candidates() -> list[dict[str, Any]]:
    questions = (
        "대한민국의 수도는 어디야?",
        "2025년에 개봉한 영화 중 평점이 가장 높은 작품은 뭐야?",
    )
    return [
        {
            "input": question,
            "expected_output": NO_ANSWER,
            "question_type": "문서 밖",
            "source_movie_id": None,
            "source_movie_title": None,
            "context": [],
            "review_status": "검수 전",
        }
        for question in questions
    ]


def _write_candidates(
    rows: list[dict[str, Any]], path: Path = OUTPUT_PATH
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for row in rows:
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_progress() -> list[dict[str, Any]]:
    if not PROGRESS_PATH.exists():
        return []
    with PROGRESS_PATH.open(encoding="utf-8") as progress_file:
        return [json.loads(line) for line in progress_file if line.strip()]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Review or move it before generating a new candidate set."
        )

    documents = load_movie_documents()
    if len(documents) < CANDIDATES_PER_TYPE:
        raise ValueError("At least 8 movie Documents are needed to generate candidates.")

    rows = _read_progress()
    for index, (question_type, description) in enumerate(QUESTION_TYPES):
        existing_rows = [row for row in rows if row["question_type"] == question_type]
        needed = max(0, CANDIDATES_PER_TYPE - len(existing_rows))
        type_rows: list[dict[str, Any]] = []
        if needed:
            existing_questions = {
                " ".join(str(row["input"]).split()).casefold()
                for row in existing_rows
            }
            try:
                type_rows = _candidate_rows_for_type(
                    documents,
                    index,
                    question_type,
                    description,
                    needed,
                    existing_questions,
                )
            except Exception as error:
                _write_candidates(rows, PROGRESS_PATH)
                print(f"{question_type} 후보 생성이 중단됐습니다: {type(error).__name__}: {error}")
                print(f"현재까지의 중간 결과: {PROGRESS_PATH}")
                print("API 요청 한도가 풀린 뒤 같은 명령을 다시 실행하면 이어서 생성합니다.")
                raise SystemExit(2) from error
            rows.extend(type_rows)
            _write_candidates(rows, PROGRESS_PATH)
        print(f"{question_type}: {len(existing_rows) + len(type_rows)}개 후보")

    missing_types = [
        question_type
        for question_type, _description in QUESTION_TYPES
        if sum(row["question_type"] == question_type for row in rows) < CANDIDATES_PER_TYPE
    ]
    if missing_types:
        print(f"목표 수량에 못 미친 유형: {', '.join(missing_types)}")
        _write_candidates(rows, PROGRESS_PATH)
        print(f"중간 결과: {PROGRESS_PATH}")
        raise SystemExit(2)

    final_rows = rows + _document_out_candidates()
    _write_candidates(final_rows)
    PROGRESS_PATH.unlink(missing_ok=True)

    in_scope_rows = [row for row in final_rows if row["source_movie_id"] is not None]
    movie_count = len({row["source_movie_id"] for row in in_scope_rows})
    print(f"전체 후보: {len(final_rows)}개")
    print(f"근거 영화: {movie_count}편")
    print(f"저장 위치: {OUTPUT_PATH}")
if __name__ == "__main__":
    main()

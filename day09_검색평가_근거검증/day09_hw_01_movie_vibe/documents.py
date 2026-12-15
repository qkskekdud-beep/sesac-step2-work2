"""Build one LangChain Document per movie in movies_2026.jsonl."""

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document


DATA_PATH = Path(__file__).resolve().parent / "data" / "movies_2026.jsonl"
METADATA_FIELDS = (
    "id",
    "title",
    "original_title",
    "release_date",
    "genres",
    "runtime",
    "vote_average",
    "vote_count",
    "original_language",
    "directors",
    "directors_original",
    "cast",
    "cast_original",
    "poster_path",
)


def _display(value: Any) -> str:
    if value is None:
        return "정보 없음"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "정보 없음"
    return str(value)


def movie_to_document(movie: dict[str, Any]) -> Document:
    """Convert one movie record into a searchable Document."""
    page_content = "\n".join(
        (
            f"한국어 제목: {_display(movie.get('title'))}",
            f"원제: {_display(movie.get('original_title'))}",
            f"장르: {_display(movie.get('genres'))}",
            f"개봉일: {_display(movie.get('release_date'))}",
            f"상영 시간(분): {_display(movie.get('runtime'))}",
            f"평점: {_display(movie.get('vote_average'))} (투표 수: {_display(movie.get('vote_count'))})",
            f"원어 코드: {_display(movie.get('original_language'))}",
            f"감독 이름: {_display(movie.get('directors'))}",
            f"감독 원어 이름: {_display(movie.get('directors_original'))}",
            f"출연 이름: {_display(movie.get('cast'))}",
            f"출연 원어 이름: {_display(movie.get('cast_original'))}",
            f"줄거리: {_display(movie.get('overview'))}",
        )
    )
    metadata = {field: movie.get(field) for field in METADATA_FIELDS}
    return Document(page_content=page_content, metadata=metadata)


def load_movie_documents(data_path: Path = DATA_PATH) -> list[Document]:
    """Read the JSONL file and return one Document for each movie."""
    documents = []
    with data_path.open(encoding="utf-8") as movies_file:
        for line in movies_file:
            if line.strip():
                documents.append(movie_to_document(json.loads(line)))
    return documents


def main() -> None:
    documents = load_movie_documents()
    movie_count = sum(1 for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip())
    example = next(
        document
        for document in documents
        if any(
            not re.search(r"[가-힣]", name)
            for field in ("directors", "cast")
            for name in document.metadata[field]
        )
    )

    print(f"영어 이름이 포함된 영화: {example.metadata['title']}")
    print("Document 전체 출력:")
    print(example)
    print(f"영화 수: {movie_count}")
    print(f"Document 수: {len(documents)}")
    print(f"영화 수와 Document 수가 같은가: {movie_count == len(documents)}")


if __name__ == "__main__":
    main()

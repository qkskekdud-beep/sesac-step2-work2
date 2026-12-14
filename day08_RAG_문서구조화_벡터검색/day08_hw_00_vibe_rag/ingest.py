"""4단계 적재: 2단계 청크를 로컬 Chroma에 저장합니다."""

import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from embed import make_embeddings


HERE = Path(__file__).resolve().parent
INPUT_PATH = HERE / "outputs" / "chunks.json"
PERSIST_DIRECTORY = HERE / "chroma_db"
COLLECTION_NAME = "youth_welfare_chunks"


def load_chunks():
    """저장한 청크를 읽고 Chroma가 받을 수 있는 metadata만 남깁니다."""
    rows = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    documents = []
    ids = []

    for row in rows:
        metadata = {
            key: value
            for key, value in row["metadata"].items()
            if isinstance(value, (str, int, float, bool))
        }
        documents.append(Document(page_content=row["page_content"], metadata=metadata))
        ids.append(f"chunk-{row['metadata']['chunk_id']}")

    return documents, ids


def main():
    documents, ids = load_chunks()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=make_embeddings(),
        persist_directory=str(PERSIST_DIRECTORY),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )

    vector_store.add_documents(documents=documents, ids=ids)
    stored_count = vector_store._collection.count()

    print(f"만든 청크: {len(documents)}개")
    print(f"Chroma 저장 청크: {stored_count}개")
    print(f"저장 위치: {PERSIST_DIRECTORY}")
    if stored_count != len(documents):
        raise RuntimeError("저장된 청크 수가 만든 청크 수와 다릅니다.")


if __name__ == "__main__":
    main()

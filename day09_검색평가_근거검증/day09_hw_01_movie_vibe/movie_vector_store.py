"""Embed movie Documents and search them in a persistent local Chroma store."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from documents import load_movie_documents


TASK_DIR = Path(__file__).resolve().parent
CHROMA_DIR = TASK_DIR / "chroma_db"
MODEL_CACHE_DIR = TASK_DIR / ".model_cache"
COLLECTION_NAME = "movies_2026"
EMBEDDING_MODEL = "hotchpotch/bekko-embedding-v1-a25m"


def create_embeddings() -> HuggingFaceEmbeddings:
    """Load Bekko locally and normalize vectors for cosine similarity."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True},
        cache_folder=str(MODEL_CACHE_DIR),
        show_progress=True,
    )


def create_vector_store(embeddings: HuggingFaceEmbeddings) -> Chroma:
    """Open the persistent movie collection using cosine distance."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def index_movie_documents(
    vector_store: Chroma,
    documents: list[Document] | None = None,
) -> int:
    """Upsert every movie under its stable source ID and return the collection size."""
    if documents is None:
        documents = load_movie_documents()
    ids = [str(document.metadata["id"]) for document in documents]
    vector_store.add_documents(documents=documents, ids=ids)
    return vector_store._collection.count()


def search_movies(
    vector_store: Chroma,
    query: str,
    k: int = 3,
) -> list[tuple[Document, float]]:
    """Return the k closest movie Documents with relevance scores."""
    return vector_store.similarity_search_with_relevance_scores(query=query, k=k)


def main() -> None:
    documents = load_movie_documents()
    embeddings = create_embeddings()
    vector_store = create_vector_store(embeddings)

    after_first_index = index_movie_documents(vector_store, documents)
    after_second_index = index_movie_documents(vector_store, documents)

    print(f"Document 수: {len(documents)}")
    print(f"첫 적재 후 Chroma 영화 수: {after_first_index}")
    print(f"두 번째 적재 후 Chroma 영화 수: {after_second_index}")
    print(f"Document 수와 같은가: {after_second_index == len(documents)}")

    query = "닥터 둠에 맞서 서로 다른 세계의 히어로들이 다시 뭉치는 영화"
    print(f"\n질문: {query}")
    print("상위 검색 결과:")
    for rank, (document, score) in enumerate(search_movies(vector_store, query, k=3), start=1):
        print(
            f"{rank}. {document.metadata['title']} "
            f"({document.metadata['original_title']}) | 관련도={score:.4f}"
        )


if __name__ == "__main__":
    main()

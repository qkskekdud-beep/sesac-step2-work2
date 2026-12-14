"""5단계 검색: 질문과 절 메타데이터 필터로 관련 청크를 찾습니다."""

import json
from pathlib import Path

from langchain_chroma import Chroma

from embed import make_embeddings
from ingest import COLLECTION_NAME, PERSIST_DIRECTORY


HERE = Path(__file__).resolve().parent
OUTPUT_PATH = HERE / "outputs" / "search_results.json"
TOP_K = 3

QUESTIONS = [
    {
        "number": 1,
        "query": "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?",
        "section": "고용지원",
    },
    {
        "number": 2,
        "query": "국민내일배움카드로 훈련을 받을 때 근로장려금 수급자는 훈련비를 최대 몇 퍼센트까지 지원받습니까?",
        "section": "고용지원",
    },
    {
        "number": 3,
        "query": "창업기숙사 서울센터의 정원은 몇 명입니까?",
        "section": "주거지원",
    },
    {
        "number": 4,
        "query": "해외일경험지원사업(WELL)으로 호주에 가면 국가별 지원금은 얼마입니까?",
        "section": "고용지원",
    },
    {
        "number": 5,
        "query": "청년월세 지원으로 받을 수 있는 임대료 지원 한도는 모두 얼마입니까?",
        "section": "주거지원",
    },
]


def make_vector_store():
    """기존 청크가 저장된 Chroma 컬렉션을 엽니다."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=make_embeddings(),
        persist_directory=str(PERSIST_DIRECTORY),
    )


def search_chunks(query, metadata_filter=None, k=TOP_K, vector_store=None):
    """질문과 선택적 metadata 필터로 청크를 찾고 유사도와 함께 돌려줍니다."""
    if vector_store is None:
        vector_store = make_vector_store()

    matches = vector_store.similarity_search_with_score(
        query,
        k=k,
        filter=metadata_filter,
    )

    results = []
    for document, cosine_distance in matches:
        results.append(
            {
                "page": document.metadata.get("page"),
                "section": document.metadata.get("section"),
                "similarity": round(1 - cosine_distance, 6),
                "cosine_distance": round(cosine_distance, 6),
                "page_content": document.page_content,
            }
        )
    return results


def main():
    vector_store = make_vector_store()
    searches = []

    for question in QUESTIONS:
        for label, metadata_filter in (
            ("unfiltered", None),
            ("section", {"section": question["section"]}),
        ):
            searches.append(
                {
                    "question_number": question["number"],
                    "query": question["query"],
                    "search_type": label,
                    "filter": metadata_filter,
                    "results": search_chunks(
                        question["query"],
                        metadata_filter=metadata_filter,
                        k=TOP_K,
                        vector_store=vector_store,
                    ),
                }
            )

    output = {
        "top_k": TOP_K,
        "similarity_note": "similarity = 1 - cosine_distance",
        "searches": searches,
    }
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"검색 실행: {len(searches)}회 (평가 문항 5개 × 필터 유무 2가지)")
    print(f"상위 결과 수: 각 검색 {TOP_K}개")
    print(f"결과 저장: {OUTPUT_PATH}")

    first_unfiltered = searches[0]["results"]
    first_filtered = searches[1]["results"]
    print("\n[평가 문항 1번 상위 결과 비교]")
    print("순위 | 필터 없음 (쪽/절/유사도) | 고용지원 필터 (쪽/절/유사도)")
    for rank, (unfiltered, filtered) in enumerate(
        zip(first_unfiltered, first_filtered), start=1
    ):
        print(
            f"{rank} | {unfiltered['page']}쪽 / {unfiltered['section']} / "
            f"{unfiltered['similarity']:.4f} | {filtered['page']}쪽 / "
            f"{filtered['section']} / {filtered['similarity']:.4f}"
        )

    filter_sections = [result["section"] for result in first_filtered]
    all_match = all(section == "고용지원" for section in filter_sections)
    print(f"필터 결과 절 이름: {filter_sections}")
    print(f"모두 고용지원 절인가: {'예' if all_match else '아니요'}")
    if not all_match:
        raise RuntimeError("절 이름 필터 결과에 선택한 절 이외의 결과가 있습니다.")


if __name__ == "__main__":
    main()

"""3단계 임베딩: bekko 로컬 임베딩 객체와 간단한 확인 실행."""

from langchain_huggingface import HuggingFaceEmbeddings


MODEL_NAME = "hotchpotch/bekko-embedding-v1-a25m"


def make_embeddings():
    """bekko 임베딩 객체를 만들어 돌려줍니다."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )


def main():
    question = "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?"
    embeddings = make_embeddings()
    vector = embeddings.embed_query(question)
    length = sum(value * value for value in vector) ** 0.5

    print(f"질문: {question}")
    print(f"벡터 앞 5개 값: {vector[:5]}")
    print(f"차원: {len(vector)}")
    print(f"벡터 길이: {length:.6f}")


if __name__ == "__main__":
    main()

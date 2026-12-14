import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


HERE = Path(__file__).resolve().parent
INPUT_PATH = HERE / "outputs" / "parsed_elements.json"
OUTPUT_PATH = HERE / "outputs" / "chunks.json"

SPLIT_THRESHOLD = 1_000
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def make_chunks(elements):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = []

    for source_element_index, element in enumerate(elements):
        text = element["page_content"].strip()
        if not text:
            continue

        metadata = dict(element["metadata"])
        document = Document(page_content=text, metadata=metadata)

        if metadata.get("category") != "table" and len(text) > SPLIT_THRESHOLD:
            parts = splitter.split_documents([document])
        else:
            parts = [document]

        for part_index, part in enumerate(parts):
            part.metadata["source_element_index"] = source_element_index
            part.metadata["split_index"] = part_index
            part.metadata["chunk_id"] = len(chunks)
            chunks.append(part)

    return chunks


def main():
    elements = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    chunks = make_chunks(elements)
    serialized = [
        {"page_content": chunk.page_content, "metadata": chunk.metadata}
        for chunk in chunks
    ]
    OUTPUT_PATH.write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"파싱 요소: {len(elements)}개")
    print(f"저장 청크: {len(chunks)}개")
    print(f"저장 위치: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

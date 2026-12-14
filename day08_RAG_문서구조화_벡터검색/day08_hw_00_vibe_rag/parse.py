"""청년 복지 안내서를 요소별로 읽고 인쇄된 쪽 번호와 절 이름을 붙인다."""

import json
import re
from collections import Counter
from html import unescape
from itertools import groupby
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader


PDF = Path("data/youth_welfare_2026.pdf")
OUTPUT = Path("outputs/parsed_elements.json")


def parse_pdf() -> list[Document]:
    load_dotenv()
    loader = UpstageDocumentParseLoader(
        file_path=str(PDF), split="element", output_format="html", coordinates=True
    )
    return loader.load()


def extract_page_number(bottom: str) -> int | None:
    # 아래쪽에는 쪽 번호 외에 발행 연도(네 자리)도 있다.
    numbers = re.findall(r"\b\d{1,3}\b", bottom)
    return int(numbers[0]) if len(numbers) == 1 else None


def extract_section(top: str) -> str | None:
    # 서비스 번호와 절 이름이 한 요소이거나 두 요소로 나뉘어 있다.
    match = re.fullmatch(r"\d+\s*([가-힣]+)", top.strip())
    return match.group(1) if match else None


def add_metadata(elements: list[Document]) -> None:
    section = None
    previous_page = None
    for pdf_page, group in groupby(elements, key=lambda doc: doc.metadata["page"]):
        docs = list(group)
        top, bottom = [], []
        for doc in docs:
            y = doc.metadata["coordinates"][0]["y"]
            text = unescape(re.sub(r"<[^>]+>", " ", doc.page_content)).strip()
            if y < 0.10:
                top.append(text)
            elif y > 0.90:
                bottom.append(text)

        page = extract_page_number(" ".join(bottom))
        if page is None or (previous_page is not None and page != previous_page + 1):
            raise ValueError(f"PDF {pdf_page}번째 면의 쪽 번호 확인 필요: {bottom}")
        if top:
            section = extract_section(" ".join(top))
        if not section:
            raise ValueError(f"PDF {pdf_page}번째 면의 절 이름 확인 필요: {top}")

        for doc in docs:
            doc.metadata.update(pdf_page=pdf_page, page=page, section=section)
        previous_page = page


def save_elements(elements: list[Document], path: Path) -> None:
    records = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in elements
    ]
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    elements = parse_pdf()
    if not elements:
        raise ValueError("파싱된 요소가 없습니다.")
    add_metadata(elements)
    save_elements(elements, OUTPUT)
    pages = {doc.metadata["page"] for doc in elements}
    print(f"{len(pages)}쪽, 요소 {len(elements)}개 저장 완료 → {OUTPUT}")
    print(Counter(doc.metadata["category"] for doc in elements))


if __name__ == "__main__":
    main()

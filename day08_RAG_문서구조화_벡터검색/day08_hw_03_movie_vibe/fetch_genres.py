import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


API_URL = "https://api.themoviedb.org/3/genre/movie/list"


def main() -> int:
    load_dotenv()
    api_key = os.getenv("TMDB_API_KEY")

    print(f"TMDB_API_KEY 설정 여부: {'설정됨' if api_key else '없음'}")
    if not api_key:
        return 1

    try:
        response = requests.get(
            API_URL,
            params={"api_key": api_key, "language": "ko-KR"},
            timeout=30,
        )
    except requests.RequestException:
        print("요청 실패: 네트워크 오류")
        return 1

    print(f"응답 상태 코드: {response.status_code}")
    if response.status_code != 200:
        return 1

    try:
        response_data = response.json()
        genres = [
            {"id": genre["id"], "name": genre["name"]}
            for genre in response_data["genres"]
        ]
    except (ValueError, KeyError, TypeError):
        print("응답 형식을 확인할 수 없습니다.")
        return 1

    output_path = Path(__file__).parent / "outputs" / "genres.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(genres, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("한국어 장르 이름:")
    for genre in genres:
        print(f"- {genre['name']}")
    print(f"저장 위치: {output_path.relative_to(Path(__file__).parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

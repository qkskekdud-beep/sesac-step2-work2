"""YouTube Data API로 영상을 검색하고 상세 정보를 읽는 도구."""

import os
from pathlib import Path
import re

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
API_BASE = "https://www.googleapis.com/youtube/v3"


class SearchVideosInput(BaseModel):
    """YouTube 영상 검색 입력."""

    query: str = Field(description="검색할 영상 주제나 검색어")
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="반환할 영상 수, 1부터 10까지이며 기본값은 5입니다",
    )


class VideoDetailsInput(BaseModel):
    """YouTube 영상 상세 조회 입력."""

    video_id: str = Field(description="YouTube 영상 ID")


def _load_api_key() -> str | None:
    """환경 변수 또는 과제 폴더 위쪽의 .env에서 YouTube 키를 읽습니다."""
    if os.environ.get("YOUTUBE_API_KEY"):
        return os.environ["YOUTUBE_API_KEY"]
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            value = dotenv_values(env_path).get("YOUTUBE_API_KEY")
            if value:
                return value
    return None


def _api_error(response: requests.Response, action: str) -> str:
    """YouTube API 오류를 키나 내부 응답을 노출하지 않는 안내로 바꿉니다."""
    try:
        reasons = {
            error.get("reason")
            for error in response.json().get("error", {}).get("errors", [])
        }
    except (ValueError, AttributeError):
        reasons = set()
    if reasons & {"quotaExceeded", "dailyLimitExceeded"}:
        return "YouTube API 할당량을 모두 사용했습니다. 나중에 다시 시도해 주세요."
    if action == "검색":
        return "YouTube 영상 검색에 실패했습니다. API 키와 연결 상태를 확인한 뒤 다시 시도해 주세요."
    return "YouTube 영상 정보를 가져오지 못했습니다. 잠시 후 다시 시도해 주세요."


def _format_duration(value: str) -> str:
    """YouTube의 ISO 8601 재생 시간을 사람이 읽기 쉬운 형태로 바꿉니다."""
    match = re.fullmatch(
        r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?",
        value,
    )
    if not match:
        return value
    days, hours, minutes, seconds = match.groups()
    total_seconds = (
        int(days or 0) * 86400
        + int(hours or 0) * 3600
        + int(minutes or 0) * 60
        + int(float(seconds or 0))
    )
    total_minutes, remaining_seconds = divmod(total_seconds, 60)
    if total_minutes >= 60:
        total_hours, remaining_minutes = divmod(total_minutes, 60)
        return f"{total_hours}:{remaining_minutes:02}:{remaining_seconds:02}"
    return f"{total_minutes}:{remaining_seconds:02}"


@tool(args_schema=SearchVideosInput)
def search_videos(query: str, max_results: int = 5) -> str:
    """주제에 맞는 YouTube 영상을 검색합니다. 조회수나 재생 시간이 필요할 때는 결과의 video_id로 get_video_details를 호출합니다."""
    query = query.strip()
    if not query:
        return "검색어를 입력해 주세요."
    api_key = _load_api_key()
    if not api_key:
        return "YOUTUBE_API_KEY를 찾지 못했습니다. 저장소 맨 위 .env를 확인해 주세요."

    try:
        response = requests.get(
            f"{API_BASE}/search",
            params={
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results,
                "regionCode": "KR",
                "relevanceLanguage": "ko",
                "key": api_key,
            },
            timeout=20,
        )
        if response.status_code != 200:
            return _api_error(response, "검색")
        data = response.json()
    except requests.RequestException:
        return "YouTube 영상 검색에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요."
    except ValueError:
        return "YouTube 검색 응답을 읽지 못했습니다. 잠시 후 다시 시도해 주세요."

    items = data.get("items", [])
    if not items:
        return f"'{query}' 검색 결과가 없습니다. 검색어를 바꿔 주세요."

    lines = [f"YouTube 검색 결과 ({len(items)}개):"]
    for index, item in enumerate(items, start=1):
        video_id = item.get("id", {}).get("videoId")
        snippet = item.get("snippet", {})
        if not video_id:
            continue
        lines.extend(
            [
                f"{index}. {snippet.get('title', '제목 없음')}",
                f"   채널: {snippet.get('channelTitle', '채널 정보 없음')}",
                f"   video_id: {video_id}",
                f"   URL: https://www.youtube.com/watch?v={video_id}",
                f"   게시일: {snippet.get('publishedAt', '정보 없음')}",
            ]
        )
    return "\n".join(lines)


@tool(args_schema=VideoDetailsInput)
def get_video_details(video_id: str) -> str:
    """이미 알고 있는 YouTube video_id의 조회수, 좋아요 수, 재생 시간을 조회합니다."""
    video_id = video_id.strip()
    if not video_id:
        return "영상 ID를 입력해 주세요."
    api_key = _load_api_key()
    if not api_key:
        return "YOUTUBE_API_KEY를 찾지 못했습니다. 저장소 맨 위 .env를 확인해 주세요."

    try:
        response = requests.get(
            f"{API_BASE}/videos",
            params={
                "part": "snippet,statistics,contentDetails",
                "id": video_id,
                "key": api_key,
            },
            timeout=20,
        )
        if response.status_code != 200:
            return _api_error(response, "상세 조회")
        data = response.json()
    except requests.RequestException:
        return "YouTube 영상 정보 조회에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요."
    except ValueError:
        return "YouTube 영상 정보 응답을 읽지 못했습니다. 잠시 후 다시 시도해 주세요."

    items = data.get("items", [])
    if not items:
        return "영상 상세 정보를 찾지 못했습니다. ID가 잘못되었거나 영상이 비공개 또는 삭제됐을 수 있습니다."

    video = items[0]
    snippet = video.get("snippet", {})
    statistics = video.get("statistics", {})
    content_details = video.get("contentDetails", {})
    duration = content_details.get("duration")
    lines = [
        "YouTube 영상 상세 정보:",
        f"- 제목: {snippet.get('title', '정보 없음')}",
        f"- 채널: {snippet.get('channelTitle', '정보 없음')}",
        f"- video_id: {video.get('id', video_id)}",
        f"- URL: https://www.youtube.com/watch?v={video.get('id', video_id)}",
        f"- 조회수: {int(statistics['viewCount']):,}회" if "viewCount" in statistics else "- 조회수: 정보 없음",
        f"- 좋아요: {int(statistics['likeCount']):,}개" if "likeCount" in statistics else "- 좋아요: 정보 없음",
        f"- 재생 시간: {_format_duration(duration)} ({duration})" if duration else "- 재생 시간: 정보 없음",
    ]
    return "\n".join(lines)


search_videos.handle_validation_error = "검색어는 비워 둘 수 없고, 결과 수는 1부터 10까지 입력해 주세요."
get_video_details.handle_validation_error = "영상 ID를 입력해 주세요."

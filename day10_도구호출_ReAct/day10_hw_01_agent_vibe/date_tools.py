"""특일 정보와 날짜 계산 도구."""

from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
API_BASE = "http://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"


def _load_service_key() -> str | None:
    """과제 폴더와 상위 폴더의 .env에서 서비스 키를 읽습니다."""
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            value = dotenv_values(env_path).get("DATA_GO_KR_KEY")
            if value:
                os.environ["DATA_GO_KR_KEY"] = value
    return os.environ.get("DATA_GO_KR_KEY")


class MonthInput(BaseModel):
    """연도와 월 입력."""

    year: int = Field(ge=1000, le=9999, description="조회할 연도, 예: 2027")
    month: int = Field(ge=1, le=12, description="조회할 월, 1부터 12까지")


class DateInput(BaseModel):
    """목표 날짜 입력."""

    target_date: str = Field(
        description="목표 날짜를 YYYY-MM-DD 형식으로 입력합니다. 예: 2026-12-25"
    )


def _fetch_month(operation: str, year: int, month: int) -> tuple[dict | None, str | None]:
    """특일 API에서 한 달 자료를 읽고 파싱한 JSON을 돌려줍니다."""
    key = _load_service_key()
    if not key:
        return None, "DATA_GO_KR_KEY를 찾지 못했습니다. 저장소 맨 위 .env에 API 키를 설정해 주세요."

    try:
        response = requests.get(
            f"{API_BASE}/{operation}",
            params={
                "solYear": str(year),
                "solMonth": f"{month:02d}",
                "ServiceKey": key,
                "_type": "json",
                "numOfRows": 100,
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException:
        return None, "특일 정보 API에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요."
    except ValueError:
        return None, "특일 정보 API 응답을 JSON으로 읽지 못했습니다. 서비스 키와 API 상태를 확인해 주세요."

    header = data.get("response", {}).get("header", {})
    if header.get("resultCode") != "00":
        return None, f"특일 정보 API 오류: {header.get('resultMsg', '응답 오류')}"
    return data, None


def _items_from(data: dict) -> list[dict]:
    """API의 0건, 단일 객체, 배열 응답을 같은 목록 형태로 바꿉니다."""
    items = data.get("response", {}).get("body", {}).get("items", {})
    if not isinstance(items, dict):
        return []
    item = items.get("item", [])
    if isinstance(item, dict):
        return [item]
    if isinstance(item, list):
        return item
    return []


def _format_items(label: str, year: int, month: int, items: list[dict]) -> str:
    if not items:
        return f"{year}년 {month}월에는 {label}이 없습니다."
    lines = [f"{year}년 {month}월 {label}:"]
    for item in items:
        raw_date = str(item.get("locdate", ""))
        if len(raw_date) == 8:
            raw_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
        lines.append(f"- {raw_date} {item.get('dateName', '이름 없음')}")
    return "\n".join(lines)


@tool(args_schema=MonthInput)
def find_holidays(year: int, month: int) -> str:
    """지정한 연도와 월의 공휴일을 조회합니다. 기념일 질문에는 사용하지 않습니다."""
    data, error = _fetch_month("getRestDeInfo", year, month)
    if error:
        return error
    holidays = [item for item in _items_from(data) if item.get("isHoliday") == "Y"]
    return _format_items("공휴일", year, month, holidays)


@tool(args_schema=MonthInput)
def find_anniversaries(year: int, month: int) -> str:
    """지정한 연도와 월의 기념일을 조회합니다. 공휴일 질문에는 사용하지 않습니다."""
    data, error = _fetch_month("getAnniversaryInfo", year, month)
    if error:
        return error
    return _format_items("기념일", year, month, _items_from(data))


@tool(args_schema=DateInput)
def days_until(target_date: str) -> str:
    """오늘부터 목표 날짜까지 남은 날을 계산합니다. 날짜는 YYYY-MM-DD 형식입니다."""
    try:
        target = date.fromisoformat(target_date)
    except ValueError:
        return "날짜는 YYYY-MM-DD 형식의 실제 날짜로 입력해 주세요."

    today = datetime.now(timezone(timedelta(hours=9))).date()
    difference = (target - today).days
    if difference < 0:
        return f"목표 날짜({target.isoformat()})는 이미 지났습니다. {-difference}일 전입니다."
    if difference == 0:
        return f"목표 날짜({target.isoformat()})가 오늘입니다. 남은 날은 0일입니다."
    return f"목표 날짜({target.isoformat()})까지 {difference}일 남았습니다."


find_holidays.handle_validation_error = "연도는 네 자리, 월은 1 이상 12 이하 정수로 입력해 주세요."
find_anniversaries.handle_validation_error = "연도는 네 자리, 월은 1 이상 12 이하 정수로 입력해 주세요."

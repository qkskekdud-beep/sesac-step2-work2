"""공휴일, 할 일, 영상 도구를 묶은 일정·공부 도우미 에이전트."""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from date_tools import days_until, find_anniversaries, find_holidays
from todo_tools import add_todo, list_todos
from youtube_tools import get_video_details, search_videos


HERE = Path(__file__).resolve().parent
TOOLS = [
    find_holidays,
    find_anniversaries,
    days_until,
    add_todo,
    list_todos,
    search_videos,
    get_video_details,
]

SYSTEM_PROMPT = """[역할]
너는 공부와 취업 준비 일정을 돕는 한국어 도우미다.

[규칙]
- 오늘 날짜는 {today} (한국 시간)이다. 이번 달, 내년 같은 표현은 이 날짜를 기준으로 해석한다.
- 공휴일은 find_holidays, 기념일은 find_anniversaries를 사용한다.
- 어떤 날까지 남은 날을 물으면 먼저 해당 공휴일이나 기념일을 조회하고, 확인한 날짜를 days_until에 전달한다. 날짜 차이를 직접 계산하지 않는다.
- 할 일 등록은 사용자가 명시적으로 요청할 때만 add_todo를 사용한다. 할 일 조회에는 list_todos를 사용한다.
- 영상 추천에는 search_videos를 사용한다. 조회수, 좋아요, 재생 시간을 요청한 경우 검색 결과의 video_id로 get_video_details를 호출한다.
- 도구 결과에 없는 날짜, 할 일, 영상 정보, 숫자를 지어내지 않는다. 도구가 오류나 결과 없음을 돌려주면 그 내용을 알린다.
- 영상 URL은 도구가 반환한 값을 그대로 답변에 포함한다. 필요한 도구만 호출하고 불필요하게 반복하지 않는다.

[출력 형식]
- 한국어로 간결하게 답한다.
- 날짜와 특일 이름, 할 일, 영상 정보를 구분해 적고 여러 항목은 목록으로 보여 준다.
- 영상 답변에는 제목, 채널, URL을 포함하고, 도구가 돌려준 상세 정보만 덧붙인다.
- 도구 결과에 없는 값은 정보 없음 또는 결과 없음으로 표시한다.
"""


def _load_environment() -> None:
    """과제 폴더와 상위 폴더의 .env 설정을 읽습니다."""
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value


def _today_in_korea() -> str:
    """현재 한국 날짜를 ISO 형식으로 돌려줍니다."""
    korea_time = timezone(timedelta(hours=9))
    return datetime.now(korea_time).date().isoformat()


def create_schedule_agent():
    """Solar 모델과 1~3단계 도구로 요청마다 날짜가 갱신된 에이전트를 만듭니다."""
    _load_environment()
    model = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")
    prompt = SYSTEM_PROMPT.format(today=_today_in_korea())
    return create_agent(model=model, tools=TOOLS, system_prompt=prompt)

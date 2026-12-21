"""할 일과 공휴일을 제공하는 비서 MCP 서버. uv run python assistant_server.py"""

import os
import re
import sqlite3
from datetime import date
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastmcp import FastMCP

HERE = Path(__file__).resolve().parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file())
load_dotenv(ROOT / ".env")
DB_PATH = Path(os.environ.get("ASSISTANT_TODO_DB", str(HERE / "todos.db")))
HOLIDAY_URL = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo"
mcp = FastMCP("assistant")


def prepare_db():
    """서버가 도구를 제공하기 전에 DB와 테이블을 준비합니다."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS todos (id INTEGER PRIMARY KEY, date TEXT, task TEXT)")


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
def add_todo(date: str, task: str) -> str:
    """YYYY-MM-DD 날짜에 할 일을 등록하고 번호를 돌려줍니다."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("INSERT INTO todos (date, task) VALUES (?, ?)", (date, task))
        todo_id = cursor.lastrowid
    return f"{todo_id}번 할 일로 {date}에 '{task}'를 등록했습니다."


@mcp.tool(annotations={"readOnlyHint": True})
def list_todos(date: str = "") -> str:
    """날짜를 주면 그날의 할 일을, 비우면 전체 할 일을 번호와 함께 조회합니다."""
    with sqlite3.connect(DB_PATH) as conn:
        if date:
            rows = conn.execute("SELECT id, date, task FROM todos WHERE date = ? ORDER BY id", (date,)).fetchall()
        else:
            rows = conn.execute("SELECT id, date, task FROM todos ORDER BY date, id").fetchall()
    if not rows:
        return "등록된 할 일이 없습니다."
    return "\n".join(f"{todo_id}번 {row_date} {task}" for todo_id, row_date, task in rows)


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True})
def update_todo(todo_id: int, date: str = "", task: str = "") -> str:
    """번호로 할 일의 날짜나 내용을 수정합니다. 빈 항목은 그대로 둡니다."""
    if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT date, task FROM todos WHERE id = ?", (todo_id,)).fetchone()
        if row is None:
            return f"{todo_id}번 할 일이 없습니다. list_todos 로 번호 확인이 필요합니다."
        new_date, new_task = date or row[0], task or row[1]
        conn.execute("UPDATE todos SET date = ?, task = ? WHERE id = ?", (new_date, new_task, todo_id))
    return f"{todo_id}번 할 일을 {new_date} '{new_task}'로 바꿨습니다."


@mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True})
def delete_todo(todo_id: int) -> str:
    """번호로 할 일을 삭제합니다."""
    with sqlite3.connect(DB_PATH) as conn:
        deleted = conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,)).rowcount
    if not deleted:
        return f"{todo_id}번 할 일이 없습니다. list_todos 로 번호 확인이 필요합니다."
    return f"{todo_id}번 할 일을 지웠습니다."


@mcp.tool(annotations={"readOnlyHint": True})
def find_public_holidays(year: int, month: int) -> str:
    """공공데이터 API로 해당 연도와 월의 공휴일 날짜와 이름을 조회합니다."""
    if not 1 <= month <= 12:
        return "월은 1 이상 12 이하 정수입니다."
    key = os.getenv("DATA_GO_KR_KEY")
    if not key:
        return "특일 정보를 받지 못했습니다. .env 의 DATA_GO_KR_KEY 확인이 필요합니다."
    try:
        response = requests.get(HOLIDAY_URL, params={"solYear": year, "solMonth": f"{month:02d}",
                                "ServiceKey": key, "_type": "json", "numOfRows": 50}, timeout=10)
        response.raise_for_status()
        body = response.json()["response"]
        if body["header"]["resultCode"] != "00":
            return "특일 정보를 받지 못했습니다. API 응답과 인증키 확인이 필요합니다."
        items = body["body"]["items"] or {"item": []}
        found = items["item"]
        found = found if isinstance(found, list) else [found]
        lines = []
        for item in found:
            day = str(item["locdate"])
            lines.append(f"{day[:4]}-{day[4:6]}-{day[6:]} {item['dateName']}")
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return "특일 정보를 받지 못했습니다. API 연결과 인증키 확인이 필요합니다."
    return "\n".join(lines) if lines else f"{year}년 {month}월에는 공휴일이 없습니다."


@mcp.tool(annotations={"readOnlyHint": True})
def days_until(target_date: str) -> str:
    """오늘부터 YYYY-MM-DD 날짜까지 남은 일수를 계산합니다."""
    text = str(target_date).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return "날짜 형식이 올바르지 않습니다. YYYY-MM-DD 형식이 필요합니다."
    try:
        target = date.fromisoformat(text)
    except ValueError:
        return f"{text}은 존재하지 않는 날짜입니다. 날짜 확인이 필요합니다."
    left = (target - date.today()).days
    if left < 0:
        return f"{text}은 이미 지난 날짜입니다."
    return f"오늘부터 {text}까지 {left}일 남았습니다."


if __name__ == "__main__":
    prepare_db()
    mcp.run()

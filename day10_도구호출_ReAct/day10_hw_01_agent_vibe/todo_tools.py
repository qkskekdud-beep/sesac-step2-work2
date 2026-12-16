"""SQLite에 할 일을 등록하고 조회하는 도구."""

from contextlib import closing
from datetime import date
import re
import sqlite3
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field


DB_PATH = Path(__file__).resolve().with_name("todos.db")


class AddTodoInput(BaseModel):
    """할 일 등록 입력."""

    content: str = Field(description="등록할 할 일 내용")
    due_date: str = Field(description="할 일 날짜를 YYYY-MM-DD 형식으로 입력합니다")


class ListTodosInput(BaseModel):
    """할 일 조회 입력."""

    due_date: str | None = Field(
        default=None,
        description="특정 날짜의 할 일만 볼 때 YYYY-MM-DD로 입력합니다. 생략하면 전체 할 일을 조회합니다.",
    )


def _valid_date(value: str) -> bool:
    """YYYY-MM-DD 형식이며 달력에 존재하는 날짜인지 확인합니다."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _initialize_db(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE IF NOT EXISTS todos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            due_date TEXT NOT NULL
        )"""
    )


@tool(args_schema=AddTodoInput)
def add_todo(content: str, due_date: str) -> str:
    """할 일 내용과 날짜를 SQLite에 등록합니다. 날짜는 YYYY-MM-DD 형식이어야 합니다."""
    content = content.strip()
    if not content:
        return "할 일 내용이 비어 있습니다. 등록할 내용을 입력해 주세요."
    if not _valid_date(due_date):
        return "날짜를 YYYY-MM-DD 형식의 실제 날짜로 입력해 주세요. 예: 2026-12-25"

    try:
        with closing(sqlite3.connect(DB_PATH)) as connection:
            with connection:
                _initialize_db(connection)
                cursor = connection.execute(
                    "INSERT INTO todos (content, due_date) VALUES (?, ?)",
                    (content, due_date),
                )
                todo_id = cursor.lastrowid
    except sqlite3.Error:
        return "할 일을 저장하지 못했습니다. 잠시 후 다시 시도해 주세요."

    return f"할 일을 등록했습니다. (번호: {todo_id})\n- {due_date} {content}"


@tool(args_schema=ListTodosInput)
def list_todos(due_date: str | None = None) -> str:
    """할 일을 조회합니다. 날짜를 주면 그날만, 생략하면 전체 목록을 보여 줍니다."""
    if due_date is not None and not _valid_date(due_date):
        return "날짜를 YYYY-MM-DD 형식의 실제 날짜로 입력해 주세요. 예: 2026-12-25"

    try:
        with closing(sqlite3.connect(DB_PATH)) as connection:
            connection.row_factory = sqlite3.Row
            with connection:
                _initialize_db(connection)
                if due_date is None:
                    rows = connection.execute(
                        "SELECT id, content, due_date FROM todos ORDER BY due_date, id"
                    ).fetchall()
                else:
                    rows = connection.execute(
                        "SELECT id, content, due_date FROM todos WHERE due_date = ? ORDER BY id",
                        (due_date,),
                    ).fetchall()
    except sqlite3.Error:
        return "할 일을 조회하지 못했습니다. 잠시 후 다시 시도해 주세요."

    if not rows:
        if due_date is None:
            return "등록된 할 일이 없습니다."
        return f"{due_date}에 등록된 할 일이 없습니다."

    heading = "전체 할 일" if due_date is None else f"{due_date} 할 일"
    lines = [f"{heading}:"]
    lines.extend(f"- ({row['id']}) {row['due_date']} {row['content']}" for row in rows)
    return "\n".join(lines)


add_todo.handle_validation_error = "할 일 내용과 날짜를 입력해 주세요. 날짜는 YYYY-MM-DD 형식이어야 합니다."
list_todos.handle_validation_error = "조회 날짜는 YYYY-MM-DD 형식으로 입력하거나 생략해 주세요."

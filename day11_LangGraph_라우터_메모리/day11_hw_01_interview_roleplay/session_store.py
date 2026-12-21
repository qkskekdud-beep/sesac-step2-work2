"""checkpoint.db의 세션 목록 메타데이터를 관리한다."""

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "checkpoint.db"


def _now() -> str:
    """현재 시각을 UTC ISO 8601 문자열로 반환한다."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    """세션 메타데이터 읽기·쓰기에 쓸 새 SQLite 연결을 연다."""
    connection = sqlite3.connect(DB_PATH, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_sessions_table() -> None:
    """세션 목록 테이블을 필요할 때 만든다."""
    connection = _connect()
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                thread_id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                job TEXT NOT NULL,
                interviewer TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.commit()
    finally:
        connection.close()


def create_session(company: str, job: str) -> dict[str, Any]:
    """새 UUID thread_id와 회사·직무 메타데이터를 저장한다."""
    thread_id = str(uuid.uuid4())
    created_at = _now()
    connection = _connect()
    try:
        connection.execute(
            """
            INSERT INTO sessions (thread_id, company, job, interviewer, created_at, updated_at)
            VALUES (?, ?, ?, NULL, ?, ?)
            """,
            (thread_id, company, job, created_at, created_at),
        )
        connection.commit()
    finally:
        connection.close()
    return get_session(thread_id)


def get_session(thread_id: str) -> dict[str, Any]:
    """thread_id로 세션 목록 행 하나를 반환한다."""
    connection = _connect()
    try:
        row = connection.execute(
            "SELECT * FROM sessions WHERE thread_id = ?", (thread_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"세션을 찾을 수 없습니다: {thread_id}")
        return dict(row)
    finally:
        connection.close()


def list_sessions() -> list[dict[str, Any]]:
    """최근 수정한 세션부터 목록을 반환한다."""
    connection = _connect()
    try:
        rows = connection.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC, created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def update_session_interviewer(thread_id: str, interviewer: str) -> None:
    """처음 면접관을 고른 뒤 목록의 면접관과 수정 시각을 갱신한다."""
    connection = _connect()
    try:
        cursor = connection.execute(
            "UPDATE sessions SET interviewer = ?, updated_at = ? WHERE thread_id = ?",
            (interviewer, _now(), thread_id),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"세션을 찾을 수 없습니다: {thread_id}")
        connection.commit()
    finally:
        connection.close()


def touch_session(thread_id: str) -> None:
    """성공한 그래프 실행 뒤 마지막 수정 시각을 갱신한다."""
    connection = _connect()
    try:
        cursor = connection.execute(
            "UPDATE sessions SET updated_at = ? WHERE thread_id = ?",
            (_now(), thread_id),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"세션을 찾을 수 없습니다: {thread_id}")
        connection.commit()
    finally:
        connection.close()

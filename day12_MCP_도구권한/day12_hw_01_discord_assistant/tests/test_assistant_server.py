"""모델 없이 stdio로 서버를 실행하고 새 임시 DB로 도구를 확인합니다."""

import asyncio
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

HERE = Path(__file__).resolve().parent.parent
SERVER = HERE / "assistant_server.py"


async def main():
    with tempfile.TemporaryDirectory(prefix="assistant_test_") as tmp:
        db_path = Path(tmp) / "test_todos.db"
        transport = StdioTransport(command=sys.executable, args=[str(SERVER)],
                                   env={"ASSISTANT_TODO_DB": str(db_path)})
        async with Client(transport) as client:
            tools = await client.list_tools()
            expected = {"add_todo": False, "list_todos": True, "update_todo": False,
                        "delete_todo": False, "find_public_holidays": True, "days_until": True}
            print("도구 목록")
            assert {tool.name for tool in tools} == set(expected)
            for tool in tools:
                read_only = tool.annotations.read_only_hint if tool.annotations else None
                print(f"- {tool.name}: 읽기 전용={read_only}")
                assert read_only is expected[tool.name]

            async def call(name, args):
                result = await client.call_tool(name, args)
                text = result.content[0].text
                print(f"{name}({args}) -> {text}")
                return text

            day = (date.today() + timedelta(days=1)).isoformat()
            assert "등록된 할 일이 없습니다" in await call("list_todos", {})
            assert "1번" in await call("add_todo", {"date": day, "task": "RAG 평가 노트 정리"})
            assert "RAG 평가 노트 정리" in await call("list_todos", {"date": day})
            assert "수정한 노트" in await call("update_todo", {"todo_id": 1, "task": "수정한 노트"})
            assert "수정한 노트" in await call("list_todos", {})
            assert "지웠습니다" in await call("delete_todo", {"todo_id": 1})
            assert "등록된 할 일이 없습니다" in await call("list_todos", {})
            assert "1일 남았습니다" in await call("days_until", {"target_date": day})
            await call("find_public_holidays", {"year": 2027, "month": 5})
            print("임시 DB로 도구 확인을 마쳤습니다.")


if __name__ == "__main__":
    asyncio.run(main())

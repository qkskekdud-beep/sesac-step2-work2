"""stdio로 비서와 디스코드 서버를 묶어 도구와 연습 채널을 확인합니다."""

import asyncio
import json
import threading
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.group import ClientGroup
from fastmcp.client.transports import StdioTransport

HERE = Path(__file__).resolve().parent.parent
ROOT = next(path for path in HERE.parents if (path / "pyproject.toml").is_file())
PRACTICE_SERVER_ID = "1584467893049892866"
PRACTICE_CHANNEL_ID = "1584468011174207528"


def transport(settings, extra_env, stderr):
    """mcp.json 설정으로 서버를 실행하고 필요한 환경 변수만 더합니다."""
    command = settings["command"]
    if os.name == "nt" and command == "npx":
        command = shutil.which("npx.cmd") or "npx.cmd"
    return StdioTransport(command=command, args=settings["args"], env=extra_env,
                          cwd=str(HERE), log_file=stderr, keep_alive=False)


async def main():
    load_dotenv(ROOT / ".env")
    token = os.getenv("DISCORD_TOKEN")
    if not token:
        raise SystemExit("저장소 맨 위 .env에 DISCORD_TOKEN 설정이 필요합니다.")
    servers = json.loads((HERE / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    read_fd, write_fd = os.pipe()
    logs = []
    def collect_logs():
        with os.fdopen(read_fd, "r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                logs.append(line)
    threading.Thread(target=collect_logs, daemon=True).start()
    with tempfile.TemporaryDirectory(prefix="assistant_group_") as tmp, os.fdopen(write_fd, "w", encoding="utf-8") as stderr:
        group = ClientGroup({
            "assistant": Client(transport(servers["assistant"],
                                {"ASSISTANT_TODO_DB": str(Path(tmp) / "todos.db")}, stderr), timeout=120),
            "discord": Client(transport(servers["discord"], {"DISCORD_TOKEN": token}, stderr), timeout=120),
        })
        async with group:
            tools = await group.list_tools()
            print(f"묶은 도구: {len(tools)}개")
            for tool in tools:
                read_only = tool.annotations.read_only_hint if tool.annotations else None
                print(f"- {tool.name}: 읽기 전용={read_only}")
            assert all(tool.name.startswith(("assistant_", "discord_")) for tool in tools)

            async def read_tool(name, arguments):
                result = await group.call_tool(name, arguments, raise_on_error=False)
                text = result.content[0].text.replace(token, "[토큰 숨김]")
                if result.is_error:
                    print(f"{name} 오류: {text}")
                    log_text = "".join(logs).lower()
                    if "disallowed intents" in log_text or "privileged intent" in log_text:
                        print("원인: 필요한 봇 Intent가 비활성화되어 있습니다.")
                    elif "invalid token" in log_text or "token_invalid" in log_text:
                        print("원인: 디스코드가 봇 토큰을 거부했습니다.")
                    elif "auto-login failed" in log_text:
                        print("원인: 봇 자동 로그인이 실패했습니다. 네트워크와 봇 설정을 확인하세요.")
                    raise RuntimeError("읽기 도구 호출 실패")
                return json.loads(text)

            info = await read_tool("discord_discord_get_server_info", {"guildId": PRACTICE_SERVER_ID})
            channels = info["channels"]["details"]["text"]
            print("\n텍스트 채널")
            for channel in channels:
                print(f"- {channel['name']}: {channel['id']}")
            assert any(c["name"] == "공부" and c["id"] == PRACTICE_CHANNEL_ID for c in channels)
            assert any(c["name"] == "알림" for c in channels)

            result = await read_tool("discord_discord_read_messages",
                                     {"channelId": PRACTICE_CHANNEL_ID, "limit": 10})
            print(f"\n공부 채널 최근 메시지: {result['messageCount']}개")
            for message in result["messages"]:
                print(f"- {message['author']['username']}: {message['content']}")
            if not result["messages"] or not any(message["content"] for message in result["messages"]):
                raise RuntimeError("메시지 내용이 비어 있습니다. Message Content Intent와 채널 권한을 확인하세요.")
            print("\n두 서버와 연습 채널 읽기 확인 완료")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"확인 실패: {type(exc).__name__}. 봇 Intent, 채널 권한과 서버 연결을 확인하세요.")
        raise SystemExit(1)

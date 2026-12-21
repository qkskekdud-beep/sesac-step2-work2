"""3단계 권한 정책: 비서에 넘길 도구와 승인받을 도구를 고릅니다."""

from langchain.agents.middleware import HumanInTheLoopMiddleware

# README의 3단계 권한 정책표와 같은, ClientGroup으로 묶은 뒤의 도구 이름입니다.
POLICY = {
    "assistant_list_todos": "바로 실행",
    "assistant_find_public_holidays": "바로 실행",
    "assistant_days_until": "바로 실행",
    "assistant_add_todo": "승인 후 실행",
    "assistant_update_todo": "승인 후 실행",
    "assistant_delete_todo": "승인 후 실행",
    "discord_discord_list_servers": "바로 실행",
    "discord_discord_get_server_info": "바로 실행",
    "discord_discord_read_messages": "바로 실행",
    "discord_discord_add_reaction": "바로 실행",
    "discord_discord_send": "승인 후 실행",
    "discord_discord_delete_message": "금지",
    "discord_discord_delete_channel": "금지",
    "discord_discord_set_channel_permissions": "금지",
}


def select_tools(tools):
    """정책에 있는 바로 실행·승인 후 실행 도구만 선택합니다."""
    return [tool for tool in tools if POLICY.get(tool.name) in {"바로 실행", "승인 후 실행"}]


def approval_settings():
    """승인 후 실행인 도구의 묶인 이름과 허용할 결정을 돌려줍니다."""
    return {name: {"allowed_decisions": ["approve", "reject"]}
            for name, policy in POLICY.items() if policy == "승인 후 실행"}


def approval_middleware():
    """정책에 따라 실행 전에 승인 또는 거절을 받습니다."""
    return HumanInTheLoopMiddleware(interrupt_on=approval_settings())

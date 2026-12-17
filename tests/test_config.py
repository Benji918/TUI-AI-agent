import os
from pathlib import Path
from unittest.mock import patch

import pytest

from tui_ai_agent.config import Settings


def test_settings_expand_environment_references_in_mcp_config() -> None:
    with patch.dict(
        os.environ,
        {
            "MCP_SERVERS_JSON": (
                '{"calendar":{"transport":"stdio","command":"server",'
                '"env":{"CLIENT_ID":"${CLIENT_ID}"}}}'
            ),
            "CLIENT_ID": "local-client",
        },
        clear=False,
    ):
        settings = Settings.from_env()

    assert settings.mcp_servers["calendar"]["env"]["CLIENT_ID"] == "local-client"


def test_settings_reject_unset_mcp_environment_references() -> None:
    with patch.dict(
        os.environ,
        {
            "MCP_SERVERS_JSON": (
                '{"calendar":{"transport":"stdio","env":{"KEY":"${MISSING_KEY}"}}}'
            )
        },
        clear=False,
    ):
        os.environ.pop("MISSING_KEY", None)
        with pytest.raises(ValueError, match="MISSING_KEY"):
            Settings.from_env()


def test_default_mcp_servers_use_google_calendar_and_tasks() -> None:
    with patch.dict(os.environ, {}, clear=True):
        settings = Settings.from_env()

    assert set(settings.mcp_servers) == {"google_calendar", "google_tasks"}
    assert settings.mcp_servers["google_calendar"]["args"] == [
        "-y",
        "@cocal/google-calendar-mcp@2.8.1",
    ]
    assert settings.mcp_servers["google_tasks"]["args"] == [
        "-y",
        "@girmmy/google-tasks-mcp-server@1.1.0",
    ]
    assert settings.model_name == "gpt-4o-mini"
    assert settings.conversation_db_path == (
        Path(__file__).resolve().parents[1] / ".data" / "conversations.sqlite3"
    )

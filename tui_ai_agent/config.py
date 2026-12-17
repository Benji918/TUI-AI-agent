from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_GOOGLE_CREDENTIALS = (
    _PROJECT_ROOT
    / "client_secret_252777608829-rst3na9lq80im0rkje6lb8dsdhou5rch.apps.googleusercontent.com.json"
)


def _default_mcp_servers() -> dict[str, dict[str, Any]]:
    credentials = (
        os.getenv("GOOGLE_OAUTH_CREDENTIALS") or str(_DEFAULT_GOOGLE_CREDENTIALS)
    )
    tasks_credentials = os.getenv("GOOGLE_TASKS_CLIENT_SECRET") or credentials
    return {
        "google_calendar": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@cocal/google-calendar-mcp@2.8.1"],
            "env": {"GOOGLE_OAUTH_CREDENTIALS": credentials},
        },
        "google_tasks": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "@girmmy/google-tasks-mcp-server@1.1.0"],
            "env": {"GOOGLE_TASKS_CLIENT_SECRET": tasks_credentials},
        },
    }


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (_PROJECT_ROOT / path).resolve()


def _expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            variable = match.group(1)
            if variable not in os.environ:
                raise ValueError(f"MCP configuration references unset variable {variable}")
            return os.environ[variable]

        return _ENV_REFERENCE.sub(replace, value)
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class Settings:
    database_url: str | None
    conversation_db_path: Path
    mcp_servers: dict[str, dict[str, Any]]
    model_name: str
    model_api_key: str | None
    model_base_url: str | None
    langfuse_enabled: bool
    tavily_api_key: str | None = None

    @classmethod
    def from_env(cls) -> Settings:
        raw_servers = os.getenv("MCP_SERVERS_JSON")
        if raw_servers is None:
            servers = _default_mcp_servers()
        else:
            try:
                parsed_servers = json.loads(raw_servers)
            except json.JSONDecodeError as error:
                raise ValueError("MCP_SERVERS_JSON must contain valid JSON") from error
            if not isinstance(parsed_servers, dict):
                raise ValueError("MCP_SERVERS_JSON must be a JSON object keyed by server name")
            servers = _expand_environment(parsed_servers)

        for name, connection in servers.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("MCP server names must be non-empty strings")
            if not isinstance(connection, dict):
                raise ValueError(f"MCP server {name!r} must have an object configuration")
            if connection.get("transport") not in {
                "stdio",
                "sse",
                "streamable_http",
                "websocket",
            }:
                raise ValueError(
                    f"MCP server {name!r} needs a supported transport "
                    "(stdio, sse, streamable_http, or websocket)"
                )

        return cls(
            database_url=os.getenv("DATABASE_URL"),
            conversation_db_path=_project_path(
                os.getenv("CONVERSATION_DB_PATH", ".data/conversations.sqlite3")
            ),
            mcp_servers=servers,
            model_name=(
                os.getenv("MODEL_NAME")
                or os.getenv("ANSWER_MODEL")
                or os.getenv("ANWSER_MODEL")
                or os.getenv("OPENAI_MODEL")
                or "gpt-4o-mini"
            ),
            model_api_key=os.getenv("OPENAI_API_KEY") or os.getenv("ALIBABA_API_KEY"),
            model_base_url=os.getenv("OPENAI_BASE_URL") or os.getenv("ALIBABA_API_URL"),
            langfuse_enabled=os.getenv("LANGFUSE_ENABLED", "true").strip().lower()
            not in {"0", "false", "no", "off"},
            tavily_api_key=os.getenv("TAVILY_API_KEY") or None,
        )

    @property
    def langfuse_configured(self) -> bool:
        return self.langfuse_enabled and all(
            os.getenv(key)
            for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
        ) and bool(os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST"))

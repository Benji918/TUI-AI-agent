from __future__ import annotations

import asyncio
import os
import sys
from urllib.parse import unquote, urlsplit

from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from tui_ai_agent.migrations import migrate_checkpointer


def _redact_database_credentials(message: str, database_url: str) -> str:
    sanitized = message.replace(database_url, "DATABASE_URL")
    parsed = urlsplit(database_url)
    for credential in (parsed.username, parsed.password):
        if credential:
            sanitized = sanitized.replace(credential, "***")
            sanitized = sanitized.replace(unquote(credential), "***")
    return sanitized


async def _migrate(database_url: str) -> None:
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    async with AsyncPostgresSaver.from_conn_string(database_url) as checkpointer:
        await migrate_checkpointer(checkpointer)


def main() -> None:
    load_dotenv(interpolate=False)
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("Configuration error: DATABASE_URL must be set.", file=sys.stderr)
        raise SystemExit(2)
    try:
        asyncio.run(_migrate(database_url))
    except Exception as error:
        message = _redact_database_credentials(str(error), database_url)
        print(f"Checkpointer migration failed ({type(error).__name__}): {message}", file=sys.stderr)
        raise SystemExit(1) from None
    print("PostgreSQL checkpointer schema is up to date.")


if __name__ == "__main__":
    main()

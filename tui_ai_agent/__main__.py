from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from tui_ai_agent.agent import build_agent
from tui_ai_agent.app import ChatApp
from tui_ai_agent.config import Settings
from tui_ai_agent.migrations import migrate_checkpointer
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


async def _run(settings: Settings) -> None:
    if not settings.database_url:
        raise ValueError("DATABASE_URL must be set to use the PostgreSQL checkpointer.")
    settings.conversation_db_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        await migrate_checkpointer(checkpointer)
        graph, mcp_client, tool_count, mcp_failures, web_search_enabled = await build_agent(
            settings,
            checkpointer,
        )
        store = ConversationStore(settings.conversation_db_path)
        monitor = LangfuseMonitor(settings)
        app = ChatApp(
            graph=graph,
            mcp_client=mcp_client,
            tool_count=tool_count,
            web_search_enabled=web_search_enabled,
            mcp_failures=mcp_failures,
            store=store,
            monitor=monitor,
        )
        try:
            await app.run_async()
        finally:
            store.close()
            monitor.flush()


def main() -> None:
    load_dotenv(interpolate=False)
    try:
        settings = Settings.from_env()
        asyncio.run(_run(settings))
    except (ValueError, OSError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

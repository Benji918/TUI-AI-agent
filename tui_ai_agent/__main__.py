from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from mcp.client.stdio import stdio_client
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from tui_ai_agent.agent import build_agent
from tui_ai_agent.app import ChatApp
from tui_ai_agent.config import Settings
from tui_ai_agent.migrations import migrate_checkpointer
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


@contextmanager
def _capture_mcp_stderr(log_path: Path) -> Iterator[None]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        original_defaults = stdio_client.__defaults__
        stdio_client.__defaults__ = (log_file,)
        try:
            yield
        finally:
            stdio_client.__defaults__ = original_defaults


@contextmanager
def _activity_log(log_path: Path) -> Iterator[logging.Logger]:
    logger = logging.getLogger("tui_ai_agent.activity")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    try:
        yield logger
    finally:
        logger.removeHandler(handler)
        handler.close()


async def _run(settings: Settings) -> None:
    settings.conversation_db_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    checkpointer_stack = AsyncExitStack()
    checkpointer: Any | None = None
    store = ConversationStore(settings.conversation_db_path)
    monitor = LangfuseMonitor(settings)
    activity_log_path = settings.conversation_db_path.with_name("agent-activity.log")

    async def load_agent() -> tuple[Any, Any, int, dict[str, str], bool]:
        nonlocal checkpointer
        if not settings.database_url:
            raise ValueError("DATABASE_URL must be set to use the PostgreSQL checkpointer.")
        if checkpointer is None:
            checkpointer = await checkpointer_stack.enter_async_context(
                AsyncPostgresSaver.from_conn_string(settings.database_url)
            )
            await migrate_checkpointer(checkpointer)
        return await build_agent(settings, checkpointer)

    with _activity_log(activity_log_path) as activity_logger:
        app = ChatApp(
            graph=None,
            mcp_client=None,
            tool_count=0,
            agent_loader=load_agent,
            activity_logger=activity_logger,
            store=store,
            monitor=monitor,
        )
        try:
            await app.run_async()
        finally:
            store.close()
            monitor.flush()
            await checkpointer_stack.aclose()


def main() -> None:
    load_dotenv(interpolate=False)
    try:
        settings = Settings.from_env()
        mcp_log_path = settings.conversation_db_path.with_name("mcp-servers.log")
        with _capture_mcp_stderr(mcp_log_path):
            asyncio.run(_run(settings))
    except (ValueError, OSError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

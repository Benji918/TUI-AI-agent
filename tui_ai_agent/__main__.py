from __future__ import annotations

import argparse
import asyncio
import logging
import os
import warnings
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from tui_ai_agent.agent import build_agent
from tui_ai_agent.app import ChatApp
from tui_ai_agent.config import Settings
from tui_ai_agent.migrations import migrate_checkpointer
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


_LOG = logging.getLogger(__name__)


def _configure_logging() -> Path:
    log_dir = Path.home() / ".daymark" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "daymark.log", encoding="utf-8")
        ],
        force=True,
    )
    logging.captureWarnings(True)
    return log_dir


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


async def _run(settings: Settings, log_dir: Path) -> None:
    settings.conversation_db_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    checkpointer_stack = AsyncExitStack()
    checkpointer: Any | None = None
    store = ConversationStore(settings.conversation_db_path)
    monitor = LangfuseMonitor(settings)
    activity_log_path = log_dir / "activity.log"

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Daymark terminal assistant")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="run an offline scripted demo with synthetic calendar and task data",
    )
    arguments = parser.parse_args(argv)
    if arguments.demo:
        from tui_ai_agent.demo import run_demo

        try:
            asyncio.run(run_demo())
        except KeyboardInterrupt:
            pass
        return

    try:
        log_dir = _configure_logging()
        load_dotenv(interpolate=False)
        settings = Settings.from_env()
        asyncio.run(_run(settings, log_dir))
    except KeyboardInterrupt:
        pass
    except Exception:
        _LOG.exception("Daymark startup failed")
        print("Daymark couldn't start. Details are in logs.")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()

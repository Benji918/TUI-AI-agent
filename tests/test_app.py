import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from textual.containers import Vertical

from tui_ai_agent.app import ChatApp
from tui_ai_agent.config import Settings
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


class EmptyGraph:
    async def aget_state(self, config):
        return SimpleNamespace(values={}, tasks=())


class PendingApprovalGraph:
    def __init__(self) -> None:
        self.pending = True
        self.approved = None

    async def aget_state(self, config):
        tasks = ()
        if self.pending:
            tasks = (
                SimpleNamespace(
                    interrupts=(
                        SimpleNamespace(
                            value={
                                "kind": "tool_approval",
                                "tool_name": "calendar_create_event",
                                "description": "Create an event",
                                "arguments": {"title": "Design review"},
                            }
                        ),
                    )
                ),
            )
        return SimpleNamespace(values={}, tasks=tasks)

    async def ainvoke(self, command, config):
        self.approved = command.resume["approved"]
        self.pending = False
        return {"messages": [AIMessage(content="The request was handled.")]}


def test_history_and_new_chat_controls_work_in_textual(tmp_path: Path) -> None:
    async def run() -> None:
        settings = Settings(
            database_url=None,
            conversation_db_path=tmp_path / "conversations.sqlite3",
            mcp_servers={},
            model_name="test",
            model_api_key="not-used",
            model_base_url=None,
            langfuse_enabled=False,
        )
        store = ConversationStore(settings.conversation_db_path)
        app = ChatApp(
            graph=EmptyGraph(),
            mcp_client=None,
            tool_count=0,
            store=store,
            monitor=LangfuseMonitor(settings),
        )

        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            await pilot.click("#history")
            assert app.query_one("#sidebar", Vertical).display
            await pilot.click("#new-chat")
            await pilot.pause()
            assert len(store.list_conversations()) == 2
        store.close()

    asyncio.run(run())


@pytest.mark.parametrize(("button_id", "expected"), [("approve", True), ("reject", False)])
def test_approval_buttons_resume_the_interrupted_agent(
    tmp_path: Path,
    button_id: str,
    expected: bool,
) -> None:
    async def run() -> None:
        settings = Settings(
            database_url=None,
            conversation_db_path=tmp_path / "conversations.sqlite3",
            mcp_servers={},
            model_name="test",
            model_api_key="not-used",
            model_base_url=None,
            langfuse_enabled=False,
        )
        store = ConversationStore(settings.conversation_db_path)
        graph = PendingApprovalGraph()
        app = ChatApp(
            graph=graph,
            mcp_client=None,
            tool_count=1,
            store=store,
            monitor=LangfuseMonitor(settings),
        )

        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            assert app.query_one("#approval-panel", Vertical).display
            await pilot.click(f"#{button_id}")
            await pilot.pause()
            assert graph.approved is expected
            assert not app.query_one("#approval-panel", Vertical).display
        store.close()

    asyncio.run(run())

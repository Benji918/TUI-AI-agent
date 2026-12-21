import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from mcp.client.stdio import stdio_client
from textual.containers import Vertical
from textual.widgets import Input, TabbedContent

from tui_ai_agent.app import ChatApp
from tui_ai_agent.__main__ import _capture_mcp_stderr
from tui_ai_agent.config import Settings
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


def test_mcp_stderr_is_captured_without_redirecting_textual_stderr(tmp_path: Path) -> None:
    log_path = tmp_path / "mcp-servers.log"
    original_defaults = stdio_client.__defaults__
    original_stderr = sys.stderr

    with _capture_mcp_stderr(log_path):
        assert stdio_client.__defaults__ is not None
        stdio_client.__defaults__[0].write("MCP server diagnostic\n")
        stdio_client.__defaults__[0].flush()
        assert sys.stderr is original_stderr

    assert log_path.read_text(encoding="utf-8") == "MCP server diagnostic\n"
    assert stdio_client.__defaults__ == original_defaults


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


def test_tui_mounts_while_agent_loader_runs_in_background(tmp_path: Path) -> None:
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
        loader_released = asyncio.Event()
        graph = EmptyGraph()

        async def load_agent():
            await loader_released.wait()
            return graph, None, 2, {}, False

        app = ChatApp(
            graph=None,
            mcp_client=None,
            tool_count=0,
            agent_loader=load_agent,
            store=store,
            monitor=LangfuseMonitor(settings),
        )

        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            assert app._loading
            assert "Connecting database and loading Google Calendar" in app._status_text
            assert app.query_one("#message-input", Input).disabled
            loader_released.set()
            assert app._startup_task is not None
            await app._startup_task
            assert app.graph is graph
            assert app.tool_count == 2
            assert not app._loading
            assert not app.query_one("#message-input", Input).disabled
        store.close()

    asyncio.run(run())


@pytest.mark.parametrize("size", [(100, 34), (80, 24)])
def test_history_and_new_chat_controls_work_in_textual(
    tmp_path: Path,
    size: tuple[int, int],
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
        app = ChatApp(
            graph=EmptyGraph(),
            mcp_client=None,
            tool_count=0,
            store=store,
            monitor=LangfuseMonitor(settings),
        )

        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await pilot.click("#history")
            assert app.query_one("#sidebar", Vertical).display
            await pilot.click("#new-chat")
            await pilot.pause()
            assert len(store.list_conversations()) == 2
        store.close()

    asyncio.run(run())


def test_agent_activity_shows_coordinator_dispatch_and_specialist_results(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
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
        app = ChatApp(
            graph=EmptyGraph(),
            mcp_client=None,
            tool_count=0,
            store=store,
            monitor=LangfuseMonitor(settings),
        )

        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            caplog.set_level("INFO", logger="tui_ai_agent.activity")
            app._record_graph_event(
                {
                    "event": "on_tool_start",
                    "name": "calendar_agent",
                    "metadata": {"agent": "coordinator"},
                    "data": {"input": {"date": "Tuesday"}},
                }
            )
            app._record_graph_event(
                {
                    "event": "on_tool_end",
                    "name": "google_calendar__list_events",
                    "metadata": {"subagent": "calendar"},
                    "data": {"output": "Found one event for Tuesday."},
                }
            )
            app._record_graph_event(
                {
                    "event": "on_tool_start",
                    "name": "tasks_agent",
                    "metadata": {"agent": "coordinator"},
                    "data": {"input": {"query": "Car service"}},
                }
            )
            app._record_graph_event(
                {
                    "event": "on_tool_end",
                    "name": "tasks_agent",
                    "metadata": {"agent": "coordinator"},
                    "data": {"output": "Car service task is due today."},
                }
            )
            activity = [
                record.getMessage()
                for record in caplog.records
                if record.name == "tui_ai_agent.activity"
            ]
            assert activity == [
                "agent=coordinator status=running step=Dispatching Calendar",
                "agent=calendar status=running step=Specialist started",
                "agent=calendar status=running step=Completed Calendar / list events",
                "agent=coordinator status=running step=Dispatching Tasks",
                "agent=tasks status=running step=Specialist started",
                "agent=tasks status=done step=Specialist returned",
                "agent=coordinator status=running step=Collected Tasks result",
            ]
            assert app._agent_status == {
                "coordinator": "RUNNING",
                "calendar": "RUNNING",
                "tasks": "DONE",
            }
            assert app._agent_activity["calendar"][-1] == (
                "RUNNING",
                "Completed Calendar / list events",
                "Found one event for Tuesday.",
            )
            assert app.query_one("#agent-activity", TabbedContent).active == "coordinator-tab"
            app.query_one("#agent-activity", TabbedContent).active = "calendar-tab"
            await pilot.pause()
            assert app.query_one("#agent-activity", TabbedContent).active == "calendar-tab"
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

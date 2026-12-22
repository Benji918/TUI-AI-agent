import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.types import Command
from textual.widgets import Footer, Header

from tui_ai_agent.app import ChatApp, PromptArea, ToolBlock, TranscriptMessage
from tui_ai_agent.config import Settings
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


class EmptyGraph:
    async def aget_state(self, config):
        return SimpleNamespace(values={"messages": []}, tasks=())

    async def ainvoke(self, value, config):
        return {"messages": [*value["messages"], AIMessage(content="A concise reply.")]}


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
                                "tool_name": "google_calendar_create_event",
                                "description": "Create an event",
                                "arguments": {
                                    "title": "Design review",
                                    "client_secret": "/private/client_secret.json",
                                },
                            }
                        ),
                    )
                ),
            )
        return SimpleNamespace(values={"messages": []}, tasks=tasks)

    async def ainvoke(self, command, config):
        assert isinstance(command, Command)
        self.approved = command.resume["approved"]
        self.pending = False
        return {"messages": [AIMessage(content="The request was handled.")]}


class MultiPendingApprovalGraph(EmptyGraph):
    def __init__(self) -> None:
        self.resume_value = None

    async def ainvoke(self, value, config):
        if isinstance(value, Command):
            self.resume_value = value.resume
            return {"messages": [AIMessage(content="Both decisions were recorded.")]}
        return {
            "messages": list(value["messages"]),
            "__interrupt__": [
                {
                    "id": "calendar-approval",
                    "value": {
                        "kind": "tool_approval",
                        "tool_name": "google_calendar_create_event",
                        "arguments": {"title": "Design review"},
                    },
                },
                {
                    "id": "tasks-approval",
                    "value": {
                        "kind": "tool_approval",
                        "tool_name": "google_tasks_create_task",
                        "arguments": {"title": "Prepare notes"},
                    },
                },
            ],
        }


class TwoSpecialistGraph:
    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.messages = []

    async def aget_state(self, config):
        return SimpleNamespace(values={"messages": list(self.messages)}, tasks=())

    async def astream_events(self, value, config, version):
        self.messages.extend(value["messages"])
        yield {
            "event": "on_tool_start",
            "name": "calendar_agent",
            "run_id": "calendar-run",
            "parent_ids": [],
            "metadata": {},
            "data": {"input": {"query": "Check this week"}},
        }
        yield {
            "event": "on_tool_start",
            "name": "tasks_agent",
            "run_id": "tasks-run",
            "parent_ids": [],
            "metadata": {},
            "data": {"input": {"query": "Check upcoming tasks"}},
        }
        for service, run_id, tool_prefix in (
            ("calendar", "calendar-run", "google_calendar"),
            ("tasks", "tasks-run", "google_tasks"),
        ):
            for index in range(4):
                yield {
                    "event": "on_tool_start",
                    "name": f"{tool_prefix}__list_items",
                    "run_id": f"{service}-tool-{index}",
                    "parent_ids": [run_id],
                    "metadata": {"subagent": service},
                    "data": {"input": {"query": "private values are not rendered"}},
                }
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

        for service, run_id, tool_prefix in (
            ("calendar", "calendar-run", "google_calendar"),
            ("tasks", "tasks-run", "google_tasks"),
        ):
            for index in range(4):
                yield {
                    "event": "on_tool_end",
                    "name": f"{tool_prefix}__list_items",
                    "run_id": f"{service}-tool-{index}",
                    "parent_ids": [run_id],
                    "metadata": {"subagent": service},
                    "data": {"output": '{"token":"/private/token.json"}'},
                }
        for service, run_id in (("calendar", "calendar-run"), ("tasks", "tasks-run")):
            yield {
                "event": "on_tool_end",
                "name": f"{service}_agent",
                "run_id": run_id,
                "parent_ids": [],
                "metadata": {},
                "data": {"output": "Internal sub-agent result"},
            }
        yield {
            "event": "on_chat_model_stream",
            "name": "ChatOpenAI",
            "run_id": "model-run",
            "parent_ids": [],
            "metadata": {},
            "data": {"chunk": AIMessageChunk(content="Both services are checked.")},
        }
        self.messages.append(AIMessage(content="Both services are checked."))


class FailingGraph(EmptyGraph):
    async def ainvoke(self, value, config):
        raise RuntimeError(
            "Traceback at /home/user/client_secret-private.json "
            "with OPENAI_API_KEY=secret-value and /home/user/token.json"
        )


def _app(
    tmp_path: Path,
    graph,
    *,
    agent_loader=None,
) -> tuple[ChatApp, ConversationStore]:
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
        graph=graph,
        mcp_client=None,
        tool_count=2,
        agent_loader=agent_loader,
        store=store,
        monitor=LangfuseMonitor(settings),
    )
    return app, store


def _plain(widget) -> str:
    rendered = widget.render()
    return getattr(rendered, "plain", str(rendered))


@pytest.mark.parametrize("size", [(80, 24), (160, 45)])
def test_single_column_ui_fits_and_keeps_prompt_focused(tmp_path: Path, size) -> None:
    async def run() -> None:
        app, store = _app(tmp_path, EmptyGraph())
        async with app.run_test(size=size):
            prompt = app.query_one("#message-input", PromptArea)
            assert prompt.has_focus
            assert not app.query(Header)
            assert not app.query(Footer)
            assert not app.query("Button")
            assert not app.query("TabbedContent")
            for selector in ("#welcome", "#transcript", "#message-input"):
                assert app.query_one(selector).region.right <= size[0]
            assert app.query_one("#message-input").region.bottom <= size[1]
        store.close()

    asyncio.run(run())


def test_enter_sends_markdown_and_keeps_history_shortcuts(tmp_path: Path) -> None:
    async def run() -> None:
        app, store = _app(tmp_path, EmptyGraph())
        async with app.run_test(size=(80, 24)) as pilot:
            prompt = app.query_one("#message-input", PromptArea)
            prompt.text = "Show my next event"
            await pilot.press("enter")
            worker = app._agent_worker
            assert worker is not None
            await worker.wait()
            assert any(
                item.speaker == "You" and item.content == "Show my next event"
                for item in app.query(TranscriptMessage)
            )
            assert any(
                item.speaker == "Daymark" and "A concise reply." in item.content
                for item in app.query(TranscriptMessage)
            )

            await pilot.press("?")
            assert any(
                "Shortcuts" in item.content for item in app.query(TranscriptMessage)
            )
            prompt.text = "/new"
            await pilot.press("enter")
            assert len(store.list_conversations()) == 2
            await pilot.press("ctrl+h")
            assert any(
                "Recent conversations" in item.content
                for item in app.query(TranscriptMessage)
            )
        store.close()

    asyncio.run(run())


def test_shift_enter_adds_a_line_to_the_growing_prompt(tmp_path: Path) -> None:
    async def run() -> None:
        app, store = _app(tmp_path, EmptyGraph())
        async with app.run_test(size=(80, 24)) as pilot:
            prompt = app.query_one("#message-input", PromptArea)
            prompt.text = "First line"
            prompt.move_cursor((0, len(prompt.text)))
            original_height = prompt.region.height
            await pilot.press("shift+enter")
            await pilot.pause()
            assert prompt.text.startswith("First line\n")
            assert prompt.region.height > original_height
        store.close()

    asyncio.run(run())


@pytest.mark.parametrize(("key", "approved"), [("1", True), ("2", False)])
def test_approval_is_explicit_and_never_displays_raw_arguments(
    tmp_path: Path,
    key: str,
    approved: bool,
) -> None:
    async def run() -> None:
        graph = PendingApprovalGraph()
        app, store = _app(tmp_path, graph)
        async with app.run_test(size=(80, 24)) as pilot:
            assert app.query_one("#approval-prompt").display
            assert graph.approved is None
            assert _plain(app.query_one("#approval-details")) == (
                "Calendar wants to create a calendar event “Design review”."
            )
            assert all(
                "client_secret" not in item.content
                and "/private/" not in item.content
                for item in app.query(TranscriptMessage)
            )
            await pilot.press(key)
            await pilot.pause()
            assert app._agent_worker is not None
            await app._agent_worker.wait()
            assert graph.approved is approved
            assert not app.query_one("#approval-prompt").display
        store.close()

    asyncio.run(run())


def test_parallel_specialists_nest_steps_and_ctrl_o_expands_results(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        graph = TwoSpecialistGraph()
        app, store = _app(tmp_path, graph)
        async with app.run_test(size=(80, 24)) as pilot:
            prompt = app.query_one("#message-input", PromptArea)
            prompt.text = "Check my calendar and tasks"
            await pilot.press("enter")
            await asyncio.wait_for(graph.started.wait(), timeout=2)
            await pilot.pause()

            assert _plain(app.query_one("#hint")) == "? for shortcuts · 2 agents active"
            blocks = list(app.query(ToolBlock))
            assert len(blocks) == 2
            assert {block.service for block in blocks} == {"Calendar", "Tasks"}
            assert all(len(block.steps) == 4 for block in blocks)
            assert all("+1 more tool uses" in _plain(block.query_one("#result")) for block in blocks)
            for selector in ("#working-status", "#message-input", "#hint"):
                region = app.query_one(selector).region
                assert region.height > 0 and region.bottom <= 24, (selector, region)

            graph.release.set()
            assert app._agent_worker is not None
            await app._agent_worker.wait()
            assert all(block.status == "success" for block in blocks)
            assert _plain(app.query_one("#hint")) == "? for shortcuts"
            assert all("Done (4 tool uses" in _plain(block.query_one("#result")) for block in blocks)
            assert all(
                "/private/token.json" not in _plain(block.query_one("#result"))
                for block in blocks
            )

            await pilot.press("ctrl+o")
            assert all(
                "Calendar result received." in _plain(block.query_one("#result"))
                or "Task result received." in _plain(block.query_one("#result"))
                for block in blocks
            )
        store.close()

    asyncio.run(run())


def test_concurrent_write_approvals_are_collected_before_resume(tmp_path: Path) -> None:
    async def run() -> None:
        graph = MultiPendingApprovalGraph()
        app, store = _app(tmp_path, graph)
        async with app.run_test(size=(80, 24)) as pilot:
            prompt = app.query_one("#message-input", PromptArea)
            prompt.text = "Create a meeting and a task"
            await pilot.press("enter")
            assert app._agent_worker is not None
            await app._agent_worker.wait()
            assert app._pending_approval["tool_name"] == "google_calendar_create_event"
            assert _plain(app.query_one("#approval-title")) == "Approval needed (1/2)"

            await pilot.press("1")
            assert app._agent_worker is None or not app._agent_worker.is_running
            assert app._pending_approval["tool_name"] == "google_tasks_create_task"
            assert _plain(app.query_one("#approval-title")) == "Approval needed (2/2)"
            assert graph.resume_value is None

            await pilot.press("2")
            assert app._agent_worker is not None
            await app._agent_worker.wait()
            assert graph.resume_value == {
                "calendar-approval": {"approved": True},
                "tasks-approval": {"approved": False},
            }
            assert any(
                "Both decisions were recorded." in item.content
                for item in app.query(TranscriptMessage)
            )
        store.close()

    asyncio.run(run())


def test_escape_cancels_worker_and_reports_unknown_write_outcome(tmp_path: Path) -> None:
    class InFlightWriteGraph(TwoSpecialistGraph):
        async def astream_events(self, value, config, version):
            self.messages.extend(value["messages"])
            yield {
                "event": "on_tool_start",
                "name": "calendar_agent",
                "run_id": "calendar-run",
                "parent_ids": [],
                "metadata": {},
                "data": {"input": {"query": "Create an event"}},
            }
            yield {
                "event": "on_tool_start",
                "name": "google_calendar__create_event",
                "run_id": "write-run",
                "parent_ids": ["calendar-run"],
                "metadata": {"subagent": "calendar"},
                "data": {"input": {"title": "Design review"}},
            }
            self.started.set()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise

    async def run() -> None:
        graph = InFlightWriteGraph()
        app, store = _app(tmp_path, graph)
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#message-input", PromptArea).text = "Create an event"
            await pilot.press("enter")
            await asyncio.wait_for(graph.started.wait(), timeout=2)
            await pilot.pause()
            assert app._write_in_flight
            await pilot.press("escape")
            await asyncio.wait_for(graph.cancelled.wait(), timeout=2)
            await pilot.pause()
            assert not app._busy
            assert any(
                "outcome is unknown" in item.content
                and "Check Calendar or Tasks" in item.content
                for item in app.query(TranscriptMessage)
            )
        store.close()

    asyncio.run(run())


def test_request_errors_are_logged_but_not_rendered(tmp_path: Path) -> None:
    async def run() -> None:
        app, store = _app(tmp_path, FailingGraph())
        async with app.run_test(size=(80, 24)) as pilot:
            app.query_one("#message-input", PromptArea).text = "Look up my plans"
            await pilot.press("enter")
            assert app._agent_worker is not None
            await app._agent_worker.wait()
            error_messages = [
                item.content
                for item in app.query(TranscriptMessage)
                if item.speaker == "Error"
            ]
            assert error_messages == [
                "Daymark couldn't complete that request. Details are in logs."
            ]
            rendered = "\n".join(
                item.content for item in app.query(TranscriptMessage)
            )
            assert "client_secret" not in rendered
            assert "token.json" not in rendered
            assert "secret-value" not in rendered
            assert "Traceback" not in rendered
        store.close()

    asyncio.run(run())


def test_startup_agent_loader_runs_as_textual_worker(tmp_path: Path) -> None:
    async def run() -> None:
        settings = Settings(
            database_url=None,
            conversation_db_path=tmp_path / "startup.sqlite3",
            mcp_servers={},
            model_name="test",
            model_api_key="not-used",
            model_base_url=None,
            langfuse_enabled=False,
        )
        store = ConversationStore(settings.conversation_db_path)
        loader_started = asyncio.Event()
        loader_release = asyncio.Event()

        async def load_agent():
            loader_started.set()
            await loader_release.wait()
            return EmptyGraph(), None, 2, {}, False

        app = ChatApp(
            graph=None,
            mcp_client=None,
            tool_count=0,
            agent_loader=load_agent,
            store=store,
            monitor=LangfuseMonitor(settings),
        )
        async with app.run_test(size=(80, 24)):
            assert app._loading
            assert app._startup_task is not None
            await asyncio.wait_for(loader_started.wait(), timeout=2)
            loader_release.set()
            await app._startup_task.wait()
            assert app.graph is not None
            assert app.tool_count == 2
            assert not app._loading
        store.close()

    asyncio.run(run())


@pytest.mark.skipif(
    os.environ.get("DAYMARK_CAPTURE_SCREENSHOTS") != "1",
    reason="set DAYMARK_CAPTURE_SCREENSHOTS=1 to write review screenshots",
)
@pytest.mark.parametrize("size", [(80, 24), (160, 45)])
def test_capture_requested_visual_states(tmp_path: Path, size) -> None:
    async def run() -> None:
        output_dir = Path(".impeccable/review/daymark")
        output_dir.mkdir(parents=True, exist_ok=True)
        states = (
            "startup",
            "idle",
            "running-two-specialists",
            "approval",
            "error",
            "expanded-output",
        )
        for state in states:
            (output_dir / f"{state}-{size[0]}x{size[1]}.svg").unlink(
                missing_ok=True
            )

        def capture(app: ChatApp, state: str) -> None:
            columns, rows = size
            app.save_screenshot(
                filename=f"{state}-{columns}x{rows}.svg",
                path=str(output_dir),
            )

        settings = Settings(
            database_url=None,
            conversation_db_path=tmp_path / "startup.sqlite3",
            mcp_servers={},
            model_name="test",
            model_api_key="not-used",
            model_base_url=None,
            langfuse_enabled=False,
        )
        store = ConversationStore(settings.conversation_db_path)
        loader_started = asyncio.Event()
        loader_release = asyncio.Event()

        async def load_agent():
            loader_started.set()
            await loader_release.wait()
            return EmptyGraph(), None, 2, {}, False

        app = ChatApp(
            graph=None,
            mcp_client=None,
            tool_count=0,
            agent_loader=load_agent,
            store=store,
            monitor=LangfuseMonitor(settings),
        )
        async with app.run_test(size=size) as pilot:
            await asyncio.wait_for(loader_started.wait(), timeout=2)
            await pilot.pause()
            capture(app, "startup")
            loader_release.set()
            assert app._startup_task is not None
            await app._startup_task.wait()
            await pilot.pause()
            capture(app, "idle")

            graph = TwoSpecialistGraph()
            app.graph = graph
            app.query_one("#message-input", PromptArea).text = "Check this week"
            await pilot.press("enter")
            await asyncio.wait_for(graph.started.wait(), timeout=2)
            await pilot.pause()
            capture(app, "running-two-specialists")
            graph.release.set()
            assert app._agent_worker is not None
            await app._agent_worker.wait()
            await pilot.press("ctrl+o")
            await pilot.pause()
            capture(app, "expanded-output")
        store.close()

        (tmp_path / "approval").mkdir()
        approval_app, approval_store = _app(
            tmp_path / "approval", PendingApprovalGraph()
        )
        async with approval_app.run_test(size=size):
            capture(approval_app, "approval")
        approval_store.close()

        (tmp_path / "error").mkdir()
        error_app, error_store = _app(tmp_path / "error", FailingGraph())
        async with error_app.run_test(size=size) as pilot:
            error_app.query_one("#message-input", PromptArea).text = "Check my plans"
            await pilot.press("enter")
            assert error_app._agent_worker is not None
            await error_app._agent_worker.wait()
            await pilot.pause()
            capture(error_app, "error")
        error_store.close()

        files = {path.name for path in output_dir.glob(f"*-{size[0]}x{size[1]}.svg")}
        assert files == {
            f"{state}-{size[0]}x{size[1]}.svg" for state in states
        }

    asyncio.run(run())

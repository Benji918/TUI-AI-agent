import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from tui_ai_agent.agent import (
    SYSTEM_PROMPT,
    _approval_guard,
    _mcp_connections_with_file_logs,
    _parallel_specialists_tool,
    _subagent_tool,
    is_write_tool,
    load_mcp_tools,
)


def test_write_tools_are_identified_by_action_token() -> None:
    assert is_write_tool("google_calendar_create_event")
    assert is_write_tool("googleCalendarCreateEvent")
    assert is_write_tool("google_tasks_mark_complete")
    assert is_write_tool("tasks_update")
    assert is_write_tool("calendar_action")


def test_read_tools_do_not_require_write_approval() -> None:
    assert not is_write_tool("google_calendar_list_events")
    assert not is_write_tool("google_tasks_get_task")
    assert not is_write_tool("tavily_web_search")


def test_mixed_calendar_and_task_requests_require_parallel_specialists() -> None:
    assert "If it needs calendar work and task-list" in SYSTEM_PROMPT
    assert "`calendar_and_tasks_agent`" in SYSTEM_PROMPT
    assert "parallel" in SYSTEM_PROMPT
    assert "short Calendar and Tasks headings" in SYSTEM_PROMPT


def test_tavily_search_tool_is_read_only(monkeypatch) -> None:
    from langchain_tavily import TavilySearch

    monkeypatch.setenv("TAVILY_API_KEY", "local-test-key")
    search = TavilySearch(
        name="tavily_web_search",
        max_results=5,
        search_depth="basic",
        include_answer="basic",
    )

    assert search.name == "tavily_web_search"
    assert not is_write_tool(search.name)


def test_mcp_tool_loading_keeps_available_servers_when_one_fails() -> None:
    class PartialMCPClient:
        async def get_tools(self, *, server_name: str):
            if server_name == "google_tasks":
                raise ExceptionGroup(
                    "server startup",
                    [RuntimeError("Connection closed"), ValueError("No cached token")],
                )
            return []

    tools, failures = asyncio.run(
        load_mcp_tools(PartialMCPClient(), ["google_calendar", "google_tasks"])
    )

    assert tools == []
    assert "google_tasks" in failures
    assert "Connection failed" in failures["google_tasks"]
    assert "No cached token" not in failures["google_tasks"]
    assert "README.md" in failures["google_tasks"]


def test_stdio_servers_get_separate_stderr_log_wrappers(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("tui_ai_agent.agent.Path.home", lambda: tmp_path)
    connections = {
        "google_calendar": {
            "transport": "stdio",
            "command": "npx",
            "args": ["-y", "calendar-server"],
            "env": {"TOKEN": "must-stay-in-env"},
        },
        "google_tasks": {
            "transport": "stdio",
            "command": "node",
            "args": ["tasks.js"],
        },
        "remote": {"transport": "sse", "url": "https://example.test/mcp"},
    }

    logged = _mcp_connections_with_file_logs(connections)

    assert logged["google_calendar"]["command"] == "bash"
    assert logged["google_calendar"]["args"] == [
        "-c",
        'exec "$0" "$@" 2>>"$HOME/.daymark/logs/google_calendar.log"',
        "npx",
        "-y",
        "calendar-server",
    ]
    assert logged["google_calendar"]["env"] == {"TOKEN": "must-stay-in-env"}
    assert logged["google_tasks"]["args"][1].endswith("google_tasks.log\"")
    assert logged["remote"] == connections["remote"]
    assert (tmp_path / ".daymark" / "logs").is_dir()


def test_stdio_wrapper_keeps_protocol_stdout_and_captures_stderr(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr("tui_ai_agent.agent.Path.home", lambda: tmp_path)
    logged = _mcp_connections_with_file_logs(
        {
            "google_calendar": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [
                    "-c",
                    "import sys; print('protocol'); print('diagnostic', file=sys.stderr)",
                ],
            }
        }
    )["google_calendar"]

    completed = subprocess.run(
        [logged["command"], *logged["args"]],
        capture_output=True,
        check=True,
        env={**os.environ, "HOME": str(tmp_path)},
        text=True,
    )

    assert completed.stdout == "protocol\n"
    assert completed.stderr == ""
    assert (
        tmp_path / ".daymark" / "logs" / "google_calendar.log"
    ).read_text(encoding="utf-8") == "diagnostic\n"


def test_mcp_servers_load_concurrently() -> None:
    async def run() -> None:
        both_started = asyncio.Event()
        started = 0

        class ConcurrentMCPClient:
            async def get_tools(self, *, server_name: str):
                nonlocal started
                started += 1
                if started == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=2)
                return []

        tools, failures = await load_mcp_tools(
            ConcurrentMCPClient(), ["google_calendar", "google_tasks"]
        )

        assert tools == []
        assert failures == {}
        assert started == 2

    asyncio.run(run())


def test_subagent_tool_passes_graph_config_and_identifies_specialist() -> None:
    async def run() -> None:
        class FakeAgent:
            async def ainvoke(self, value, config):
                assert value["messages"][0].content == "Find my next event"
                assert config["metadata"] == {
                    "trace_id": "trace-1",
                    "subagent": "calendar",
                }
                return {"messages": [AIMessage(content="Team sync, Tuesday at 10 AM.")]}

        specialist = _subagent_tool("calendar_agent", "Calendar specialist", FakeAgent())
        result = await specialist.ainvoke(
            {"query": "Find my next event"},
            config={"metadata": {"trace_id": "trace-1"}},
        )
        assert result == "Team sync, Tuesday at 10 AM."

    asyncio.run(run())


def test_coordinator_runs_calendar_and_tasks_specialists_concurrently() -> None:
    async def run() -> None:
        both_started = asyncio.Event()
        started = 0

        class ConcurrentAgent:
            async def ainvoke(self, value, config):
                nonlocal started
                started += 1
                if started == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=2)
                return {"messages": [AIMessage(content="Specialist finished.")]}

        calendar = _subagent_tool("calendar_agent", "Calendar specialist", ConcurrentAgent())
        tasks = _subagent_tool("tasks_agent", "Tasks specialist", ConcurrentAgent())
        model = ToolCallingFake(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calendar_agent",
                            "args": {"query": "Find tomorrow's events"},
                            "id": "call-calendar",
                            "type": "tool_call",
                        },
                        {
                            "name": "tasks_agent",
                            "args": {"query": "Find upcoming tasks"},
                            "id": "call-tasks",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="Calendar and tasks checked."),
            ]
        )

        result = await create_agent(model, [calendar, tasks]).ainvoke(
            {"messages": [HumanMessage(content="Check my events and tasks.")]}
        )

        assert started == 2
        assert result["messages"][-1].content == "Calendar and tasks checked."

    asyncio.run(run())


def test_paired_specialist_tool_starts_both_agents_concurrently() -> None:
    async def run() -> None:
        both_started = asyncio.Event()
        started: set[str] = set()

        class ConcurrentAgent:
            def __init__(self, name: str) -> None:
                self.name = name

            async def ainvoke(self, value, config):
                started.add(self.name)
                if len(started) == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=2)
                return {"messages": [AIMessage(content=f"{self.name} checked.")] }

        calendar = _subagent_tool(
            "calendar_agent", "Calendar specialist", ConcurrentAgent("calendar")
        )
        tasks = _subagent_tool(
            "tasks_agent", "Tasks specialist", ConcurrentAgent("tasks")
        )
        paired = _parallel_specialists_tool(calendar, tasks)

        result = await paired.ainvoke(
            {
                "calendar_query": "Check my calendar.",
                "tasks_query": "Check my tasks.",
            },
            config={"metadata": {}},
        )

        assert started == {"calendar", "tasks"}
        assert result == "Calendar: calendar checked.\nTasks: tasks checked."

    asyncio.run(run())


def test_paired_specialist_tool_runs_only_requested_domain() -> None:
    async def run() -> None:
        called: list[str] = []

        class SingleAgent:
            def __init__(self, name: str) -> None:
                self.name = name

            async def ainvoke(self, value, config):
                called.append(self.name)
                return {"messages": [AIMessage(content=f"{self.name} checked.")]}

        paired = _parallel_specialists_tool(
            _subagent_tool("calendar_agent", "Calendar specialist", SingleAgent("calendar")),
            _subagent_tool("tasks_agent", "Tasks specialist", SingleAgent("tasks")),
        )

        result = await paired.ainvoke(
            {"tasks_query": "Check my tasks."},
            config={"metadata": {}},
        )

        assert called == ["tasks"]
        assert result == "Tasks: tasks checked."

    asyncio.run(run())


def test_build_agent_exposes_one_parallel_tool_when_both_specialists_exist(
    monkeypatch,
) -> None:
    async def run() -> None:
        import tui_ai_agent.agent as agent_module
        from tui_ai_agent.config import Settings

        @tool("google_calendar_list_events")
        def calendar_read(query: str) -> str:
            """Read calendar events."""
            return "Calendar result."

        @tool("google_tasks_list_tasks")
        def tasks_read(query: str) -> str:
            """Read tasks."""
            return "Tasks result."

        client = object()
        created_tool_sets = []
        monkeypatch.setattr(
            agent_module, "ChatOpenAI", lambda **kwargs: object()
        )
        monkeypatch.setattr(
            agent_module,
            "MultiServerMCPClient",
            lambda *args, **kwargs: client,
        )
        monkeypatch.setattr(
            agent_module,
            "_mcp_connections_with_file_logs",
            lambda connections: connections,
        )

        async def load_tools(fake_client, server_names):
            return {
                "google_calendar": [calendar_read],
                "google_tasks": [tasks_read],
            }, {}

        monkeypatch.setattr(agent_module, "_load_mcp_tools_by_server", load_tools)

        def create_fake_agent(model, tools, **kwargs):
            created_tool_sets.append(list(tools))
            return object()

        monkeypatch.setattr(agent_module, "create_agent", create_fake_agent)
        settings = Settings(
            database_url=None,
            conversation_db_path=Path(":memory:"),
            mcp_servers={
                "google_calendar": {"transport": "stdio"},
                "google_tasks": {"transport": "stdio"},
            },
            model_name="test",
            model_api_key="test-key",
            model_base_url=None,
            langfuse_enabled=False,
        )

        _, returned_client, tool_count, failures, _ = await agent_module.build_agent(
            settings,
            checkpointer=object(),
        )

        coordinator_tools = created_tool_sets[-1]
        tool_names = {candidate.name for candidate in coordinator_tools}
        assert returned_client is client
        assert tool_count == 2
        assert failures == {}
        assert "calendar_and_tasks_agent" in tool_names
        assert "calendar_agent" not in tool_names
        assert "tasks_agent" not in tool_names

    asyncio.run(run())


class ToolCallingFake(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.parametrize("approved", [True, False])
def test_write_tool_pauses_and_persists_until_approval(tmp_path, approved: bool) -> None:
    async def run() -> None:
        effects: list[str] = []

        @tool
        def create_event(title: str) -> str:
            """Create a calendar event."""
            effects.append(title)
            return f"Created {title}"

        model = ToolCallingFake(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "create_event",
                            "args": {"title": "Design review"},
                            "id": "call-create-event",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Action handled."),
            ]
        )
        database = tmp_path / "checkpoints.sqlite3"
        config = {"configurable": {"thread_id": "approval-test"}}

        async with AsyncSqliteSaver.from_conn_string(str(database)) as checkpointer:
            agent = create_agent(model, [_approval_guard(create_event)], checkpointer=checkpointer)
            pending = await agent.ainvoke(
                {"messages": [HumanMessage(content="Create an event")]},
                config,
            )
            assert pending.get("__interrupt__")
            assert effects == []

        async with AsyncSqliteSaver.from_conn_string(str(database)) as checkpointer:
            agent = create_agent(model, [_approval_guard(create_event)], checkpointer=checkpointer)
            snapshot = await agent.aget_state(config)
            assert snapshot.tasks[0].interrupts
            result = await agent.ainvoke(
                Command(resume={"approved": approved}),
                config,
            )

        assert effects == (["Design review"] if approved else [])
        assert result["messages"][-1].content == "Action handled."

    asyncio.run(run())

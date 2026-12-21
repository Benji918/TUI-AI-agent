from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.types import Command

from tui_ai_agent.app import ChatApp
from tui_ai_agent.config import Settings
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


_CALENDAR_APPROVAL = {
    "kind": "tool_approval",
    "tool_name": "google_calendar_create_event",
    "description": "Create a calendar event",
    "arguments": {"title": "Planning meeting", "start": "Tuesday at 7:00 PM"},
}
_TASK_APPROVAL = {
    "kind": "tool_approval",
    "tool_name": "google_tasks_create_task",
    "description": "Create a task",
    "arguments": {"title": "Clean the house"},
}


class DemoGraph:
    """Scripted graph that emits the same event shape as the production UI expects."""

    def __init__(self) -> None:
        self.messages: list[Any] = []
        self.pending_approval: dict[str, Any] | None = None
        self.approved_actions: list[str] = []

    async def aget_state(self, config: dict[str, Any]) -> SimpleNamespace:
        tasks = ()
        if self.pending_approval is not None:
            tasks = (
                SimpleNamespace(
                    interrupts=(SimpleNamespace(value=self.pending_approval),)
                ),
            )
        return SimpleNamespace(values={"messages": list(self.messages)}, tasks=tasks)

    async def astream_events(
        self,
        value: Any,
        config: dict[str, Any],
        version: str,
    ):
        if isinstance(value, Command):
            async for event in self._resume(value):
                yield event
            return

        self.messages.extend(value.get("messages", []))
        yield self._stream("I’ll check the details, then ask before each change.")
        await asyncio.sleep(0.35)

        yield self._event(
            "on_tool_start",
            "calendar_agent",
            "demo-calendar",
            data={"input": {"query": "Check Tuesday evening availability"}},
        )
        yield self._event(
            "on_tool_start",
            "tasks_agent",
            "demo-tasks",
            data={"input": {"query": "Prepare the new task"}},
        )
        await asyncio.sleep(0.25)
        yield self._event(
            "on_tool_start",
            "google_calendar__list_events",
            "demo-calendar-read",
            parent_ids=["demo-calendar"],
            metadata={"subagent": "calendar"},
            data={"input": {}},
        )
        yield self._event(
            "on_tool_start",
            "google_tasks__list_tasks",
            "demo-tasks-read",
            parent_ids=["demo-tasks"],
            metadata={"subagent": "tasks"},
            data={"input": {}},
        )
        await asyncio.sleep(0.45)
        yield self._event(
            "on_tool_end",
            "google_calendar__list_events",
            "demo-calendar-read",
            parent_ids=["demo-calendar"],
            metadata={"subagent": "calendar"},
            data={"output": {"events": ["Team stand-up at 10:00 AM"]}},
        )
        yield self._event(
            "on_tool_end",
            "google_tasks__list_tasks",
            "demo-tasks-read",
            parent_ids=["demo-tasks"],
            metadata={"subagent": "tasks"},
            data={"output": {"tasks": ["Review project notes"]}},
        )
        yield self._event("on_tool_end", "calendar_agent", "demo-calendar")
        yield self._event("on_tool_end", "tasks_agent", "demo-tasks")

        self.messages.append(
            AIMessage(
                content="I found a Tuesday evening opening. I’ll ask before each change."
            )
        )
        self.pending_approval = _CALENDAR_APPROVAL

    async def _resume(self, command: Command):
        approval = self.pending_approval
        if approval is None:
            raise RuntimeError("The demo has no pending approval to resume.")

        approved = command.resume.get("approved") is True
        if not approved:
            self.pending_approval = None
            response = "I stopped here. No further changes were made."
            self.messages.append(AIMessage(content=response))
            yield self._stream(response)
            return

        tool_name = str(approval["tool_name"])
        self.approved_actions.append(tool_name)
        run_id = f"demo-write-{len(self.approved_actions)}"
        yield self._event(
            "on_tool_start",
            tool_name,
            run_id,
            data={"input": approval["arguments"]},
        )
        await asyncio.sleep(0.45)
        yield self._event(
            "on_tool_end",
            tool_name,
            run_id,
            data={"output": {"created": True}},
        )

        if tool_name == _CALENDAR_APPROVAL["tool_name"]:
            self.pending_approval = _TASK_APPROVAL
            return

        self.pending_approval = None
        response = (
            "Both are in. I added the planning meeting for Tuesday at 7 PM "
            "and “Clean the house” to your tasks."
        )
        self.messages.append(AIMessage(content=response))
        yield self._stream(response)

    @staticmethod
    def _stream(text: str) -> dict[str, Any]:
        return {
            "event": "on_chat_model_stream",
            "name": "DemoAssistant",
            "run_id": "demo-assistant",
            "parent_ids": [],
            "metadata": {},
            "data": {"chunk": AIMessageChunk(content=text)},
        }

    @staticmethod
    def _event(
        event_type: str,
        name: str,
        run_id: str,
        *,
        parent_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "event": event_type,
            "name": name,
            "run_id": run_id,
            "parent_ids": parent_ids or [],
            "metadata": metadata or {},
            "data": data or {},
        }


def create_demo_app() -> tuple[ChatApp, ConversationStore]:
    settings = Settings(
        database_url=None,
        conversation_db_path=Path(":memory:"),
        mcp_servers={},
        model_name="daymark-demo",
        model_api_key=None,
        model_base_url=None,
        langfuse_enabled=False,
        tavily_api_key=None,
    )
    store = ConversationStore(settings.conversation_db_path)
    app = ChatApp(
        graph=DemoGraph(),
        mcp_client=None,
        tool_count=0,
        store=store,
        monitor=LangfuseMonitor(settings),
    )
    return app, store


async def run_demo() -> None:
    app, store = create_demo_app()
    try:
        await app.run_async()
    finally:
        store.close()
        app.monitor.flush()

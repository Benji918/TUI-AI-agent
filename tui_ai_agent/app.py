from __future__ import annotations

import json
import logging
import asyncio
from datetime import datetime
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from rich.console import Group
from rich.markdown import Markdown
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


class ChatApp(App[None]):
    TITLE = "Daymark"
    SUB_TITLE = "Your calendar & task assistant"

    CSS_PATH = "styles.tcss"
    VERTICAL_BREAKPOINTS = [(0, "-compact"), (29, "-standard")]
    BINDINGS = [
        ("ctrl+n", "new_chat", "New chat"),
        ("ctrl+h", "toggle_history", "History"),
        ("ctrl+q", "quit", "Quit"),
    ]

    def __init__(
        self,
        *,
        graph: Any,
        mcp_client: Any,
        tool_count: int,
        agent_loader: Callable[
            [], Awaitable[tuple[Any, Any, int, dict[str, str], bool]]
        ] | None = None,
        web_search_enabled: bool = False,
        mcp_failures: dict[str, str] | None = None,
        activity_logger: logging.Logger | None = None,
        store: ConversationStore,
        monitor: LangfuseMonitor,
    ) -> None:
        super().__init__()
        self.graph = graph
        self.mcp_client = mcp_client
        self.tool_count = tool_count
        self.agent_loader = agent_loader
        self._loading = agent_loader is not None
        self._startup_error: str | None = None
        self._startup_task: asyncio.Task[None] | None = None
        self.web_search_enabled = web_search_enabled
        self.mcp_failures = mcp_failures or {}
        self.store = store
        self.monitor = monitor
        self.activity_logger = activity_logger or logging.getLogger("tui_ai_agent.activity")
        self.thread_id = store.ensure_conversation()
        self._history_ids: list[str] = []
        self._pending_approval: dict[str, Any] | None = None
        self._busy = False
        self._status_text = ""
        self._agent_status: dict[str, str] = {
            "coordinator": "IDLE",
            "calendar": "IDLE",
            "tasks": "IDLE",
        }
        self._agent_activity: dict[str, list[tuple[str, str, str]]] = {
            "coordinator": [],
            "calendar": [],
            "tasks": [],
        }

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="app-layout"):
            with Vertical(id="sidebar"):
                yield Label("CONVERSATIONS", id="history-heading")
                yield ListView(id="history-list")
            with Vertical(id="chat-area"):
                yield Static("", id="status-line")
                with TabbedContent(initial="coordinator-tab", id="agent-activity"):
                    with TabPane("Coordinator", id="coordinator-tab"):
                        yield Static("IDLE", id="coordinator-status")
                        yield RichLog(id="activity-coordinator", wrap=True, markup=False)
                    with TabPane("Calendar", id="calendar-tab"):
                        yield Static("IDLE", id="calendar-status")
                        yield RichLog(id="activity-calendar", wrap=True, markup=False)
                    with TabPane("Tasks", id="tasks-tab"):
                        yield Static("IDLE", id="tasks-status")
                        yield RichLog(id="activity-tasks", wrap=True, markup=False)
                yield RichLog(id="transcript", wrap=True, markup=False, auto_scroll=True)
                with Vertical(id="approval-panel"):
                    yield Label("Approval required", id="approval-heading")
                    yield Static("", id="approval-details")
                    with Horizontal(id="approval-actions"):
                        yield Button("Approve", id="approve", variant="success")
                        yield Button("Reject", id="reject", variant="error")
                with Horizontal(id="composer"):
                    yield Input(placeholder="Ask about your plans or tasks...", id="message-input")
                    yield Button("Send", id="send", variant="primary")
                with Horizontal(id="toolbar"):
                    yield Button("History", id="history")
                    yield Button("New chat", id="new-chat")
                    yield Static("Enter to send | Ctrl+H history | Ctrl+N new chat", id="hint")
        yield Footer()

    async def on_mount(self) -> None:
        self.query_one("#approval-panel", Vertical).display = False
        self.query_one("#sidebar", Vertical).display = False
        self._update_status()
        await self._refresh_history()
        if self.graph is None:
            self._add_message("Daymark", "Connecting to Calendar and Tasks services...")
            if self.agent_loader is not None:
                self._startup_task = asyncio.create_task(self._initialize_agent())
        else:
            await self._load_conversation()
        self._set_busy(False)

    async def on_unmount(self) -> None:
        if self._startup_task and not self._startup_task.done():
            self._startup_task.cancel()
            await asyncio.gather(self._startup_task, return_exceptions=True)

    async def _initialize_agent(self) -> None:
        loader = self.agent_loader
        if loader is None:
            return
        self._record_activity("coordinator", "RUNNING", "Loading MCP tools")
        try:
            result = await loader()
            (
                self.graph,
                self.mcp_client,
                self.tool_count,
                self.mcp_failures,
                self.web_search_enabled,
            ) = result
            self._loading = False
            self._update_status()
            await self._load_conversation()
            self._record_activity("coordinator", "DONE", "Agent ready")
            for server, details in self.mcp_failures.items():
                self._add_message("Error", f"{server} MCP unavailable: {details}")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._loading = False
            self._startup_error = str(error)
            self._update_status()
            self._record_activity("coordinator", "FAILED", "Agent startup failed")
            self._add_message("Error", f"Agent startup failed: {error}")
        finally:
            self._set_busy(False)

    def _update_status(self) -> None:
        if self._loading:
            tools = "Connecting database and loading Google Calendar and Tasks tools..."
        elif self._startup_error:
            tools = "Agent startup failed"
        elif self.tool_count:
            tools = f"{self.tool_count} Google MCP tools connected"
        else:
            tools = "No Google MCP tools connected"
        if self.mcp_failures:
            tools += f" | {len(self.mcp_failures)} MCP server(s) unavailable"
        search = "Tavily search on" if self.web_search_enabled else "Tavily search off"
        monitoring = "Langfuse on" if self.monitor.enabled else "Langfuse off"
        self._status_text = f"{tools}  |  {search}  |  {monitoring}"
        activity = "  |  Agent run active" if self._busy else ""
        self.query_one("#status-line", Static).update(f"{self._status_text}{activity}")

    async def _refresh_history(self) -> None:
        history = self.query_one("#history-list", ListView)
        await history.clear()
        conversations = self.store.list_conversations()
        self._history_ids = [item.thread_id for item in conversations]
        for conversation in conversations:
            await history.append(ListItem(Label(conversation.title)))

    async def _load_conversation(self) -> None:
        transcript = self.query_one("#transcript", RichLog)
        transcript.clear()
        self._clear_agent_activity()
        self._pending_approval = None
        self._show_approval(None)
        self._add_message("Daymark", "Hi! I can help organize plans, events, and tasks.")
        if self.graph is None:
            return

        snapshot = await self.graph.aget_state(self._graph_config())
        messages = snapshot.values.get("messages", [])
        if messages:
            transcript.clear()
            for message in messages:
                self._render_message(message)
        pending = self._pending_from_snapshot(snapshot)
        if pending is not None:
            self._pending_approval = pending
            self._show_approval(pending)

    def _graph_config(self, callbacks: list[Any] | None = None) -> dict[str, Any]:
        config: dict[str, Any] = {
            "configurable": {"thread_id": self.thread_id},
            "metadata": {"agent": "coordinator"},
        }
        if callbacks:
            config["callbacks"] = callbacks
        return config

    @staticmethod
    def _pending_from_snapshot(snapshot: Any) -> dict[str, Any] | None:
        for task in snapshot.tasks:
            for pending in getattr(task, "interrupts", ()):
                details = getattr(pending, "value", None)
                if isinstance(details, dict) and details.get("kind") == "tool_approval":
                    return details
        return None

    def _add_message(self, speaker: str, content: str) -> None:
        styles = {
            "You": "bold #8fc89f",
            "Daymark": "bold #8db4dc",
            "Error": "bold #e18b82",
        }
        header = Text(speaker.upper(), style=styles.get(speaker, "bold"))
        header.append(f"  {datetime.now().strftime('%H:%M')}", style="#7e898e")
        body = Markdown(content) if speaker == "Daymark" else Text(content)
        self.query_one("#transcript", RichLog).write(Group(header, body, Text("")))

    def _render_message(self, message: Any) -> None:
        if isinstance(message, HumanMessage):
            self._add_message("You", self._message_text(message.content))
        elif isinstance(message, AIMessage) and message.content:
            self._add_message("Daymark", self._message_text(message.content))

    @staticmethod
    def _message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        return json.dumps(content, ensure_ascii=False, default=str)

    def _clear_agent_activity(self) -> None:
        for agent in self._agent_activity:
            self._agent_activity[agent].clear()
            self._agent_status[agent] = "IDLE"
            self.query_one(f"#{agent}-status", Static).update("IDLE")
            self.query_one(f"#activity-{agent}", RichLog).clear()

    @staticmethod
    def _tool_label(name: str) -> str:
        if name == "calendar_agent":
            return "Calendar specialist"
        if name == "tasks_agent":
            return "Tasks specialist"
        return (
            name.replace("google_calendar", "Calendar")
            .replace("google_tasks", "Tasks")
            .replace("__", " / ")
            .replace("_", " ")
        )

    def _record_activity(
        self,
        agent: str,
        status: str,
        step: str,
        summary: str = "",
    ) -> None:
        colors = {
            "IDLE": "#8a9498",
            "RUNNING": "#8fc89f",
            "DONE": "#8db4dc",
            "FAILED": "#e18b82",
            "APPROVAL": "#e2bd73",
        }
        summary = " ".join(summary.replace("**", "").replace("`", "").split())[:120]
        self._agent_status[agent] = status
        self._agent_activity[agent].append((status, step, summary))
        self.query_one(f"#{agent}-status", Static).update(
            Text(status, style=f"bold {colors.get(status, '#d4d9d9')}")
        )
        row = Text(datetime.now().strftime("%H:%M:%S"), style="#7e898e")
        row.append(f"  {status:<8}", style=f"bold {colors.get(status, '#d4d9d9')}")
        row.append(f" {step}", style="#d5dcdd")
        if summary:
            row.append(f"  {summary}", style="#a5afb2")
        self.query_one(f"#activity-{agent}", RichLog).write(row)
        self.activity_logger.info("agent=%s status=%s step=%s", agent, status.lower(), step)

    def _record_graph_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("event", "")
        if event_type not in {"on_tool_start", "on_tool_end", "on_tool_error"}:
            return
        name = str(event.get("name", "tool"))
        metadata = event.get("metadata") or {}
        data = event.get("data") or {}
        specialist = {"calendar_agent": "calendar", "tasks_agent": "tasks"}.get(name)
        if specialist:
            label = "Calendar" if specialist == "calendar" else "Tasks"
            if event_type == "on_tool_start":
                self._record_activity("coordinator", "RUNNING", f"Dispatching {label}")
                self._record_activity(specialist, "RUNNING", "Specialist started")
            elif event_type == "on_tool_end":
                summary = self._message_text(data.get("output", ""))
                self._record_activity(specialist, "DONE", "Specialist returned", summary)
                self._record_activity("coordinator", "RUNNING", f"Collected {label} result")
            else:
                summary = self._message_text(data.get("error", "Tool failed"))
                self._record_activity(specialist, "FAILED", "Specialist failed", summary)
                self._record_activity("coordinator", "FAILED", f"{label} specialist failed")
            return

        agent = metadata.get("subagent")
        if agent not in {"calendar", "tasks"}:
            if "google_calendar" in name:
                agent = "calendar"
            elif "google_tasks" in name:
                agent = "tasks"
            else:
                agent = "coordinator"
        label = self._tool_label(name)
        if event_type == "on_tool_start":
            self._record_activity(agent, "RUNNING", f"Running {label}")
        elif event_type == "on_tool_end":
            summary = self._message_text(data.get("output", ""))
            self._record_activity(agent, "RUNNING", f"Completed {label}", summary)
        else:
            summary = self._message_text(data.get("error", "Tool failed"))
            self._record_activity(agent, "FAILED", f"Failed {label}", summary)

    async def _invoke_graph(self, value: Any, config: dict[str, Any]) -> dict[str, Any]:
        self._record_activity("coordinator", "RUNNING", "Planning request")
        if not hasattr(self.graph, "astream_events"):
            result = await self.graph.ainvoke(value, config=config)
            status = "APPROVAL" if result.get("__interrupt__") else "DONE"
            step = "Waiting for approval" if status == "APPROVAL" else "Response ready"
            self._record_activity("coordinator", status, step)
            return result

        async for event in self.graph.astream_events(value, config=config, version="v2"):
            self._record_graph_event(event)

        snapshot = await self.graph.aget_state(config)
        result = dict(snapshot.values)
        interruptions = [
            {"value": pending.value}
            for task in snapshot.tasks
            for pending in getattr(task, "interrupts", ())
        ]
        if interruptions:
            result["__interrupt__"] = interruptions
        status = "APPROVAL" if interruptions else "DONE"
        step = "Waiting for approval" if interruptions else "Response ready"
        self._record_activity("coordinator", status, step)
        return result

    def _render_new_ai_messages(self, result: dict[str, Any], start: int) -> None:
        messages = result.get("messages", [])[start:]
        for message in messages:
            if isinstance(message, AIMessage) and message.content:
                self._render_message(message)

    def _show_approval(self, details: dict[str, Any] | None) -> None:
        panel = self.query_one("#approval-panel", Vertical)
        panel.display = details is not None
        if details is None:
            return
        tool_name = str(details.get("tool_name", "requested tool"))
        arguments = json.dumps(details.get("arguments", {}), indent=2, ensure_ascii=False)
        description = str(details.get("description", ""))
        self.query_one("#approval-details", Static).update(
            Text(f"{tool_name}\n{description}\n\n{arguments}")
        )

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        await self._send_message(event.value)

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "send":
            await self._send_message(self.query_one("#message-input", Input).value)
        elif event.button.id == "history":
            self.action_toggle_history()
        elif event.button.id == "new-chat":
            await self._new_chat()
        elif event.button.id == "approve":
            await self._resolve_approval(approved=True)
        elif event.button.id == "reject":
            await self._resolve_approval(approved=False)

    async def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.list_view.id != "history-list" or event.index is None:
            return
        if 0 <= event.index < len(self._history_ids):
            self.thread_id = self._history_ids[event.index]
            self.query_one("#sidebar", Vertical).display = False
            await self._load_conversation()

    def action_toggle_history(self) -> None:
        sidebar = self.query_one("#sidebar", Vertical)
        sidebar.display = not sidebar.display

    async def action_new_chat(self) -> None:
        await self._new_chat()

    async def _new_chat(self) -> None:
        self.thread_id = self.store.create()
        await self._refresh_history()
        await self._load_conversation()
        for server, details in self.mcp_failures.items():
            self._add_message("Error", f"{server} MCP unavailable: {details}")
        self.query_one("#message-input", Input).focus()

    async def _send_message(self, text: str) -> None:
        text = text.strip()
        if not text or self.graph is None or self._loading or self._busy or self._pending_approval:
            return
        self.query_one("#message-input", Input).value = ""
        self._add_message("You", text)
        self._clear_agent_activity()
        self.store.update_title_if_new(self.thread_id, text)
        self.store.touch(self.thread_id)
        snapshot = await self.graph.aget_state(self._graph_config())
        start = len(snapshot.values.get("messages", []))
        self._set_busy(True)
        try:
            with self.monitor.trace(
                session_id=self.thread_id,
                name="chat-turn",
                input_data={"message": text},
            ) as trace:
                result = await self._invoke_graph(
                    {"messages": [HumanMessage(content=text)]},
                    self._graph_config(trace.callbacks),
                )
                self._render_new_ai_messages(result, start)
                self._handle_result(result)
                trace.update_output(self._trace_output(result, start))
        except Exception as error:
            self._record_activity("coordinator", "FAILED", "Request failed", str(error))
            self._add_message("Error", str(error))
        finally:
            self._set_busy(False)
            await self._refresh_history()

    async def _resolve_approval(self, *, approved: bool) -> None:
        if not self._pending_approval or self._busy:
            return
        pending = self._pending_approval
        self._set_busy(True)
        self._show_approval(None)
        decision = "approved" if approved else "rejected"
        self._add_message(
            "You",
            f"{decision.title()} {pending.get('tool_name', 'the requested action')}.",
        )
        try:
            snapshot = await self.graph.aget_state(self._graph_config())
            start = len(snapshot.values.get("messages", []))
            with self.monitor.trace(
                session_id=self.thread_id,
                name="human-approval",
                input_data={
                    "tool_name": pending.get("tool_name"),
                    "decision": decision,
                },
            ) as trace:
                self.monitor.event(
                    name=f"human-approval-{decision}",
                    input_data={"tool_name": pending.get("tool_name")},
                    metadata={
                        "decision": decision,
                        "argument_keys": sorted(pending.get("arguments", {}).keys()),
                    },
                )
                result = await self._invoke_graph(
                    Command(resume={"approved": approved}),
                    self._graph_config(trace.callbacks),
                )
                self._render_new_ai_messages(result, start)
                self._handle_result(result)
                trace.update_output(self._trace_output(result, start))
        except Exception as error:
            self._add_message("Error", str(error))
            snapshot = await self.graph.aget_state(self._graph_config())
            self._pending_approval = self._pending_from_snapshot(snapshot)
            self._show_approval(self._pending_approval)
        finally:
            self._set_busy(False)
            self.store.touch(self.thread_id)
            await self._refresh_history()

    def _handle_result(self, result: dict[str, Any]) -> None:
        interruptions = result.get("__interrupt__", ())
        if not interruptions:
            self._pending_approval = None
            self._show_approval(None)
            return
        interruption = interruptions[0]
        pending = (
            interruption.get("value")
            if isinstance(interruption, dict)
            else getattr(interruption, "value", None)
        )
        if not isinstance(pending, dict) or pending.get("kind") != "tool_approval":
            self._add_message("Error", "The agent paused for an unsupported interruption.")
            return
        self._pending_approval = pending
        self._show_approval(pending)
        self.monitor.event(
            name="human-approval-requested",
            input_data={"tool_name": pending.get("tool_name")},
            metadata={
                "argument_keys": sorted(pending.get("arguments", {}).keys()),
            },
        )

    def _trace_output(self, result: dict[str, Any], start: int) -> dict[str, Any]:
        if self._pending_approval:
            return {
                "status": "waiting_for_approval",
                "tool_name": self._pending_approval.get("tool_name"),
            }
        messages = result.get("messages", [])[start:]
        responses = [
            self._message_text(message.content)
            for message in messages
            if isinstance(message, AIMessage) and message.content
        ]
        return {"status": "completed", "assistant_messages": responses}

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._update_status()
        unavailable = self.graph is None or self._loading
        self.query_one("#send", Button).disabled = (
            busy or unavailable or self._pending_approval is not None
        )
        self.query_one("#approve", Button).disabled = busy
        self.query_one("#reject", Button).disabled = busy
        self.query_one("#message-input", Input).disabled = (
            busy or unavailable or self._pending_approval is not None
        )

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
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
        web_search_enabled: bool = False,
        mcp_failures: dict[str, str] | None = None,
        store: ConversationStore,
        monitor: LangfuseMonitor,
    ) -> None:
        super().__init__()
        self.graph = graph
        self.mcp_client = mcp_client
        self.tool_count = tool_count
        self.web_search_enabled = web_search_enabled
        self.mcp_failures = mcp_failures or {}
        self.store = store
        self.monitor = monitor
        self.thread_id = store.ensure_conversation()
        self._history_ids: list[str] = []
        self._pending_approval: dict[str, Any] | None = None
        self._busy = False
        self._status_text = ""
        self._agent_activity: dict[str, list[str]] = {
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
                with TabbedContent(id="agent-activity"):
                    with TabPane("Coordinator", id="coordinator-tab"):
                        yield RichLog(id="activity-coordinator", wrap=True, markup=False)
                    with TabPane("Calendar", id="calendar-tab"):
                        yield RichLog(id="activity-calendar", wrap=True, markup=False)
                    with TabPane("Tasks", id="tasks-tab"):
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
        await self._load_conversation()

    def _update_status(self) -> None:
        if self.tool_count:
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
        for agent, messages in self._agent_activity.items():
            messages.clear()
            self.query_one(f"#activity-{agent}", RichLog).clear()
        self._pending_approval = None
        self._show_approval(None)
        self._add_message("Daymark", "Hi! I can help organize plans, events, and tasks.")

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
            "You": "bold #8bd5ca",
            "Daymark": "bold #c4a7e7",
            "Error": "bold #ed8796",
        }
        line = Text(speaker.upper(), style=styles.get(speaker, "bold"))
        line.append("\n")
        line.append(content)
        line.append("\n")
        self.query_one("#transcript", RichLog).write(line)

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

    def _record_graph_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("event", "")
        if event_type not in {"on_tool_start", "on_tool_end", "on_tool_error"}:
            return
        name = str(event.get("name", "tool"))
        metadata = event.get("metadata") or {}
        agent = metadata.get("subagent")
        if agent not in {"calendar", "tasks"}:
            if name == "calendar_agent" or "google_calendar" in name:
                agent = "calendar"
            elif name == "tasks_agent" or "google_tasks" in name:
                agent = "tasks"
            else:
                agent = "coordinator"

        data = event.get("data", {})
        if event_type == "on_tool_start":
            detail = data.get("input")
            suffix = f" {self._message_text(detail)[:240]}" if detail is not None else ""
            message = f"Calling {name}{suffix}"
        elif event_type == "on_tool_error":
            message = f"{name} failed: {self._message_text(data.get('error', 'Unknown error'))[:400]}"
        else:
            output = data.get("output")
            suffix = f": {self._message_text(output)[:400]}" if output is not None else ""
            message = f"{name} completed{suffix}"

        self._agent_activity[agent].append(message)
        log = self.query_one(f"#activity-{agent}", RichLog)
        log.write(Text(message, style="cyan" if event_type == "on_tool_start" else "green"))

    async def _invoke_graph(self, value: Any, config: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(self.graph, "astream_events"):
            return await self.graph.ainvoke(value, config=config)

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
        if not text or self._busy or self._pending_approval:
            return
        self.query_one("#message-input", Input).value = ""
        self._add_message("You", text)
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
        self.query_one("#send", Button).disabled = busy or self._pending_approval is not None
        self.query_one("#approve", Button).disabled = busy
        self.query_one("#reject", Button).disabled = busy
        self.query_one("#message-input", Input).disabled = busy or self._pending_approval is not None

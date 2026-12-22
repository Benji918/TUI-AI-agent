from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Markdown, Static, TextArea

from tui_ai_agent.agent import is_write_tool
from tui_ai_agent.observability import LangfuseMonitor
from tui_ai_agent.storage import ConversationStore


_LOG = logging.getLogger("tui_ai_agent.ui")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
_HORIZONTAL_RULE = re.compile(r"(?m)^\s*(?:-{3,}|_{3,}|\*{3,})\s*$")


class PromptSubmitted(Message):
    def __init__(self, value: str) -> None:
        super().__init__()
        self.value = value


class ApprovalChoice(Message):
    def __init__(self, approved: bool) -> None:
        super().__init__()
        self.approved = approved


class ShortcutsRequested(Message):
    pass


class PromptArea(TextArea):
    async def _on_key(self, event: Any) -> None:
        app = self.app
        if getattr(app, "_pending_approval", None) is not None:
            if event.key in {"1", "2"}:
                event.stop()
                event.prevent_default()
                self.post_message(ApprovalChoice(approved=event.key == "1"))
                return

        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(PromptSubmitted(self.text))
            return
        if event.key == "shift+enter":
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if event.character == "?" and not self.text.strip():
            event.stop()
            event.prevent_default()
            self.post_message(ShortcutsRequested())
            return

        await super()._on_key(event)


class TranscriptMessage(Vertical):
    def __init__(self, speaker: str, content: str, *, streaming: bool = False) -> None:
        super().__init__(classes=f"transcript-message {speaker.lower()}")
        self.speaker = speaker
        self.content = content
        self.streaming = streaming

    def compose(self) -> ComposeResult:
        marker = {"Daymark": "⏺", "You": ">", "Error": "!"}.get(self.speaker, "⏺")
        marker_class = {
            "Daymark": "assistant-marker",
            "You": "user-marker",
            "Error": "error-marker",
        }.get(self.speaker, "assistant-marker")
        with Horizontal(classes="message-row"):
            yield Static(marker, classes=marker_class)
            if self.speaker == "You":
                yield Static(self.content, classes="user-content", markup=False)
            else:
                yield Markdown(
                    self.content,
                    open_links=False,
                    classes="message-content",
                )

    async def update_content(self, content: str) -> None:
        self.content = content
        transcript = self.app.query_one("#transcript", VerticalScroll)
        follow_tail = transcript.is_vertical_scroll_end
        if self.speaker == "You":
            self.query_one(".user-content", Static).update(content)
        else:
            await self.query_one(".message-content", Markdown).update(content)
        if follow_tail:
            transcript.scroll_end(animate=False)


class ToolBlock(Vertical):
    def __init__(self, number: int, service: str, summary: str) -> None:
        super().__init__(id=f"tool-{number}", classes="tool-block")
        self.service = service
        self.summary = summary
        self.started_at = time.monotonic()
        self.steps: list[str] = []
        self.tool_uses = 0
        self.status = "running"
        self.expanded = False

    def compose(self) -> ComposeResult:
        with Horizontal(classes="tool-heading"):
            yield Static("⏺", id="marker", classes="tool-marker running")
            yield Static(
                f"{self.service}({self.summary})",
                id="title",
                classes="tool-title",
                markup=False,
            )
        yield Static("", id="result", classes="tool-result", markup=False)

    def add_step(self, text: str) -> int:
        self.steps.append(text)
        self.tool_uses += 1
        self.refresh_result()
        return len(self.steps) - 1

    def update_step(self, index: int, text: str) -> None:
        if 0 <= index < len(self.steps):
            self.steps[index] = text
            self.refresh_result()

    def finish(self, *, success: bool) -> None:
        self.status = "success" if success else "failure"
        self.refresh_result()

    def set_expanded(self, expanded: bool) -> None:
        self.expanded = expanded
        self.refresh_result()

    def refresh_result(self) -> None:
        marker = self.query_one("#marker", Static)
        marker.remove_class("running", "success", "failure")
        marker.add_class(self.status)
        result = self.query_one("#result", Static)
        transcript = self.app.query_one("#transcript", VerticalScroll)
        follow_tail = transcript.is_vertical_scroll_end

        if self.status == "running":
            steps = self.steps if self.expanded else self.steps[-3:]
            lines = [f"  ⎿  {step}" for step in steps]
            remaining = max(self.tool_uses - len(steps), 0)
            if remaining:
                lines.append(f"     +{remaining} more tool uses (ctrl+o to expand)")
            if not lines:
                lines.append("  ⎿  Working…")
            result.update("\n".join(lines))
            if follow_tail:
                transcript.scroll_end(animate=False)
            return

        if not self.expanded:
            elapsed = max(time.monotonic() - self.started_at, 0)
            units = "tool use" if self.tool_uses == 1 else "tool uses"
            elapsed_text = f"{elapsed:.1f}s"
            if self.status == "success":
                result.update(f"  ⎿  Done ({self.tool_uses} {units} · {elapsed_text})")
            else:
                result.update(f"  ⎿  Couldn't complete that step. Details in logs.")
            if follow_tail:
                transcript.scroll_end(animate=False)
            return

        lines = [f"  ⎿  {step}" for step in self.steps]
        if not lines:
            lines.append("  ⎿  No additional steps.")
        result.update("\n".join(lines))
        if follow_tail:
            transcript.scroll_end(animate=False)


@dataclass
class _ToolRun:
    block: ToolBlock
    delegated: bool = False
    nested: bool = False
    step_index: int | None = None


class ChatApp(App[None]):
    TITLE = "Daymark"
    CSS_PATH = "styles.tcss"
    BINDINGS = [
        ("ctrl+n", "new_chat", "New chat"),
        ("ctrl+h", "toggle_history", "History"),
        ("ctrl+o", "toggle_details", "Expand activity"),
        ("escape", "interrupt", "Interrupt"),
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
        ]
        | None = None,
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
        self._startup_failed = False
        self._startup_task: Any | None = None
        self._status_timer: Any | None = None
        self.web_search_enabled = web_search_enabled
        self.mcp_failures = mcp_failures or {}
        self.store = store
        self.monitor = monitor
        self.activity_logger = activity_logger or logging.getLogger(
            "tui_ai_agent.activity"
        )
        self.thread_id = store.ensure_conversation()
        self._history_ids: list[str] = []
        self._pending_approval: dict[str, Any] | None = None
        self._pending_approvals: list[tuple[str | None, dict[str, Any]]] = []
        self._approval_responses: list[bool | None] = []
        self._approval_index = 0
        self._busy = False
        self._request_started = 0.0
        self._request_revision = 0
        self._agent_worker: Any | None = None
        self._write_in_flight = False
        self._approval_in_progress = False
        self._streaming_message: TranscriptMessage | None = None
        self._streaming_text = ""
        self._tool_counter = 0
        self._tool_runs: dict[str, _ToolRun] = {}
        self._delegations: dict[str, ToolBlock] = {}
        self._write_runs: set[str] = set()
        self._tool_blocks: list[ToolBlock] = []
        self._activity_expanded = False

    def compose(self) -> ComposeResult:
        with Vertical(id="app-shell"):
            with Vertical(id="content"):
                with Vertical(id="welcome"):
                    yield Static("✦ Daymark", id="welcome-title", markup=False)
                    yield Static(
                        "Your calendar & task assistant",
                        id="welcome-description",
                        markup=False,
                    )
                    with Horizontal(id="service-status"):
                        yield Static("Calendar", classes="service-label")
                        yield Static("●", id="calendar-status", classes="service-dot")
                        yield Static("·", classes="service-separator")
                        yield Static("Tasks", classes="service-label")
                        yield Static("●", id="tasks-status", classes="service-dot")
                        yield Static("·", classes="service-separator")
                        yield Static("Web search", classes="service-label")
                        yield Static("●", id="web-status", classes="service-dot")
                yield VerticalScroll(id="transcript")
                yield Static("", id="working-status", markup=False)
                with Vertical(id="approval-prompt"):
                    yield Static("Approval needed", id="approval-title")
                    yield Static("", id="approval-details", markup=False)
                    yield Static(
                        "1. Yes    2. No, tell Daymark what to do differently",
                        id="approval-options",
                        markup=False,
                    )
                yield PromptArea(
                    "",
                    id="message-input",
                    placeholder="Ask about your plans or tasks…",
                    soft_wrap=True,
                    show_line_numbers=False,
                    highlight_cursor_line=False,
                )
                yield Static(
                    "? for shortcuts",
                    id="hint",
                    markup=False,
                )

    async def on_mount(self) -> None:
        self.query_one("#approval-prompt", Vertical).display = False
        self._update_service_status()
        self._update_activity_hint()
        self._update_working_status()
        self._status_timer = self.set_interval(0.5, self._update_working_status)
        await self._refresh_history()
        if self.graph is None:
            if self.agent_loader is not None:
                await self._add_message(
                    "Daymark", "Connecting to Calendar and Tasks…"
                )
                self._startup_task = self.run_worker(
                    self._initialize_agent(),
                    name="daymark-startup",
                    group="startup",
                    exit_on_error=False,
                )
            else:
                await self._add_message(
                    "Daymark", "Hi! I can help organize plans, events, and tasks."
                )
        else:
            await self._load_conversation()
        self.query_one("#message-input", PromptArea).focus()

    async def on_unmount(self) -> None:
        self._request_revision += 1
        if self._status_timer is not None:
            self._status_timer.stop()
        if self._startup_task is not None and self._startup_task.is_running:
            self._startup_task.cancel()
        if self._agent_worker is not None and self._agent_worker.is_running:
            self._agent_worker.cancel()

    async def _initialize_agent(self) -> None:
        loader = self.agent_loader
        if loader is None:
            return
        try:
            (
                self.graph,
                self.mcp_client,
                self.tool_count,
                self.mcp_failures,
                self.web_search_enabled,
            ) = await loader()
            self._loading = False
            self._update_service_status()
            await self._load_conversation()
            for server_name in self.mcp_failures:
                await self._add_message(
                    "Error", self._service_failure_message(server_name)
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOG.exception("Daymark agent startup failed")
            self._loading = False
            self._startup_failed = True
            self._update_service_status()
            await self._add_message(
                "Error", "Daymark couldn't connect. Details are in logs."
            )

    def _update_service_status(self) -> None:
        for service, widget_id in (
            ("google_calendar", "calendar-status"),
            ("google_tasks", "tasks-status"),
        ):
            widget = self.query_one(f"#{widget_id}", Static)
            widget.remove_class("connecting", "connected", "unavailable")
            if self._loading:
                widget.update("◌")
                widget.add_class("connecting")
            elif service in self.mcp_failures or self._startup_failed:
                widget.update("○")
                widget.add_class("unavailable")
            elif self.tool_count:
                widget.update("●")
                widget.add_class("connected")
            else:
                widget.update("○")
                widget.add_class("inactive")

        web = self.query_one("#web-status", Static)
        web.remove_class("connecting", "connected", "unavailable")
        if self._loading:
            web.update("◌")
            web.add_class("connecting")
        elif self.web_search_enabled:
            web.update("●")
            web.add_class("connected")
        else:
            web.update("○")
            web.add_class("inactive")

    def _update_activity_hint(self) -> None:
        active = len(self._delegations)
        activity = ""
        if active:
            unit = "agent" if active == 1 else "agents"
            activity = f" · {active} {unit} active"
        self.query_one("#hint", Static).update(f"? for shortcuts{activity}")

    def _update_working_status(self) -> None:
        status = self.query_one("#working-status", Static)
        if not self._busy:
            status.update("")
            return
        elapsed = max(time.monotonic() - self._request_started, 0)
        verb = "Writing" if self._write_in_flight else "Thinking"
        status.update(f"✻ {verb}… ({elapsed:.0f}s · esc to interrupt)")

    async def _refresh_history(self) -> None:
        conversations = self.store.list_conversations()
        self._history_ids = [item.thread_id for item in conversations]

    async def _load_conversation(self) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.remove_children()
        self._tool_blocks.clear()
        self._tool_runs.clear()
        self._delegations.clear()
        self._update_activity_hint()
        self._set_pending_approvals([])
        if self.graph is None:
            await self._add_message(
                "Daymark", "Hi! I can help organize plans, events, and tasks."
            )
            return

        try:
            snapshot = await self.graph.aget_state(self._graph_config())
        except Exception:
            _LOG.exception("Unable to load Daymark conversation")
            await self._add_message(
                "Error", "Daymark couldn't load this conversation. Details are in logs."
            )
            return

        messages = snapshot.values.get("messages", [])
        if messages:
            for message in messages:
                await self._render_message(message)
        else:
            await self._add_message(
                "Daymark", "Hi! I can help organize plans, events, and tasks."
            )
        self._set_pending_approvals(self._pending_approvals_from_snapshot(snapshot))

    def _graph_config(self, callbacks: list[Any] | None = None) -> dict[str, Any]:
        config: dict[str, Any] = {
            "configurable": {"thread_id": self.thread_id},
            "metadata": {"agent": "coordinator"},
        }
        if callbacks:
            config["callbacks"] = callbacks
        return config

    @staticmethod
    def _pending_approvals_from_snapshot(
        snapshot: Any,
    ) -> list[tuple[str | None, dict[str, Any]]]:
        approvals = []
        for task in snapshot.tasks:
            for pending in getattr(task, "interrupts", ()):
                details = getattr(pending, "value", None)
                if isinstance(details, dict) and details.get("kind") == "tool_approval":
                    interrupt_id = getattr(pending, "id", None)
                    approvals.append(
                        (str(interrupt_id) if interrupt_id is not None else None, details)
                    )
        return approvals

    @staticmethod
    def _approval_requests_from_interrupts(
        interruptions: Any,
    ) -> list[tuple[str | None, dict[str, Any]]] | None:
        approvals = []
        for interruption in interruptions:
            if isinstance(interruption, dict):
                details = interruption.get("value")
                interrupt_id = interruption.get("id")
            else:
                details = getattr(interruption, "value", None)
                interrupt_id = getattr(interruption, "id", None)
            if not isinstance(details, dict) or details.get("kind") != "tool_approval":
                return None
            approvals.append(
                (str(interrupt_id) if interrupt_id is not None else None, details)
            )
        return approvals

    def _set_pending_approvals(
        self,
        approvals: list[tuple[str | None, dict[str, Any]]],
    ) -> None:
        self._pending_approvals = approvals
        self._approval_responses = [None] * len(approvals)
        self._approval_index = 0
        self._pending_approval = approvals[0][1] if approvals else None
        self._show_approval(self._pending_approval)

    @staticmethod
    def _approval_resume_value(
        approvals: list[tuple[str | None, dict[str, Any]]],
        responses: list[bool | None],
    ) -> dict[str, Any]:
        if len(approvals) != len(responses) or any(
            response is None for response in responses
        ):
            raise ValueError("Every pending approval needs a decision.")
        values = [{"approved": response} for response in responses]
        if len(values) == 1:
            return values[0]
        if any(interrupt_id is None for interrupt_id, _ in approvals):
            raise ValueError("Concurrent approvals require interrupt identifiers.")
        return {
            interrupt_id: value
            for (interrupt_id, _), value in zip(approvals, values, strict=True)
            if interrupt_id is not None
        }

    async def _append_widget(self, widget: Any) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        follow_tail = transcript.is_vertical_scroll_end
        await transcript.mount(widget)
        if follow_tail:
            transcript.scroll_end(animate=False)

    async def _add_message(
        self,
        speaker: str,
        content: str,
        *,
        streaming: bool = False,
    ) -> TranscriptMessage:
        message = TranscriptMessage(
            speaker,
            self._clean_display_text(content),
            streaming=streaming,
        )
        await self._append_widget(message)
        return message

    async def _render_message(self, message: Any) -> None:
        if isinstance(message, HumanMessage):
            await self._add_message("You", self._message_text(message.content))
        elif isinstance(message, AIMessage) and message.content:
            await self._add_message("Daymark", self._message_text(message.content))

    @staticmethod
    def _clean_display_text(text: str) -> str:
        cleaned = _CONTROL_CHARS.sub("", _ANSI_ESCAPE.sub("", text))
        return _HORIZONTAL_RULE.sub("", cleaned)

    @staticmethod
    def _message_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text = []
            for item in content:
                if isinstance(item, str):
                    text.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    text.append(item["text"])
                elif isinstance(getattr(item, "text", None), str):
                    text.append(item.text)
            return "\n".join(text)
        if content is None:
            return ""
        if isinstance(content, dict):
            return str(content.get("text", "Daymark returned a structured response."))
        return str(content)

    @staticmethod
    def _service_failure_message(server_name: str) -> str:
        normalized = server_name.lower()
        if "calendar" in normalized:
            return "Calendar couldn't connect. Details are in logs."
        if "task" in normalized:
            return "Tasks couldn't connect. Details are in logs."
        return "A connected service couldn't start. Details are in logs."

    @staticmethod
    def _service_for_tool(name: str, metadata: dict[str, Any] | None = None) -> str:
        subagent = (metadata or {}).get("subagent")
        if subagent == "calendar" or "calendar" in name.lower():
            return "Calendar"
        if subagent == "tasks" or "tasks" in name.lower() or "task" in name.lower():
            return "Tasks"
        if "tavily" in name.lower() or "search" in name.lower():
            return "Web search"
        return "Daymark"

    @staticmethod
    def _format_tool_activity(name: str, service: str) -> str:
        normalized = name.lower().replace("__", "_").replace("-", "_")
        if "search" in normalized or "tavily" in normalized:
            return "Searching the web"
        if service == "Calendar":
            if any(word in normalized for word in ("create", "insert", "add")):
                return "Preparing a calendar event"
            if any(word in normalized for word in ("update", "edit", "move")):
                return "Updating a calendar event"
            if any(word in normalized for word in ("delete", "remove")):
                return "Removing a calendar event"
            return "Checking calendar events"
        if service == "Tasks":
            if any(word in normalized for word in ("create", "insert", "add")):
                return "Preparing a task"
            if any(word in normalized for word in ("update", "edit", "move")):
                return "Updating a task"
            if any(word in normalized for word in ("delete", "remove")):
                return "Removing a task"
            return "Checking tasks"
        return "Using a connected service"

    @staticmethod
    def _format_calendar_result(name: str, result: Any, failed: bool) -> str:
        if failed:
            return "Calendar couldn't complete that step. Details are in logs."
        if any(action in name.lower() for action in ("create", "update", "delete")):
            return "Calendar action completed."
        return "Calendar result received."

    @staticmethod
    def _format_tasks_result(name: str, result: Any, failed: bool) -> str:
        if failed:
            return "Tasks couldn't complete that step. Details are in logs."
        if any(action in name.lower() for action in ("create", "update", "delete")):
            return "Task action completed."
        return "Task result received."

    @staticmethod
    def _format_web_search_result(name: str, result: Any, failed: bool) -> str:
        if failed:
            return "Web search couldn't complete. Details are in logs."
        return "Search results received."

    @staticmethod
    def _format_generic_tool_result(name: str, result: Any, failed: bool) -> str:
        if failed:
            return "That step couldn't be completed. Details are in logs."
        return "Step completed."

    def _format_tool_result(
        self,
        name: str,
        service: str,
        result: Any = None,
        *,
        failed: bool = False,
    ) -> str:
        formatter = {
            "Calendar": self._format_calendar_result,
            "Tasks": self._format_tasks_result,
            "Web search": self._format_web_search_result,
        }.get(service, self._format_generic_tool_result)
        return formatter(name, result, failed)

    def _new_tool_block(self, service: str, summary: str) -> ToolBlock:
        self._tool_counter += 1
        block = ToolBlock(self._tool_counter, service, summary)
        self._tool_blocks.append(block)
        return block

    async def _record_graph_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("event", "")
        if event_type == "on_chat_model_stream":
            await self._stream_assistant_chunk(event)
            return
        if event_type not in {"on_tool_start", "on_tool_end", "on_tool_error"}:
            return

        name = str(event.get("name", "tool"))
        if name == "calendar_and_tasks_agent":
            return
        run_id = str(event.get("run_id", ""))
        parent_ids = [str(parent) for parent in event.get("parent_ids", ())]
        metadata = event.get("metadata") or {}
        data = event.get("data") or {}
        service = self._service_for_tool(name, metadata)

        if name in {"calendar_agent", "tasks_agent"}:
            if event_type == "on_tool_start":
                service = "Calendar" if name == "calendar_agent" else "Tasks"
                tool_input = data.get("input") or {}
                query = (
                    tool_input.get("query", "")
                    if isinstance(tool_input, dict)
                    else str(tool_input)
                )
                summary = self._clean_display_text(str(query)).strip()
                summary = " ".join(summary.split())[:72] or (
                    "Calendar request" if service == "Calendar" else "Task request"
                )
                block = self._new_tool_block(service, summary)
                await self._append_widget(block)
                self._delegations[run_id] = block
                self._tool_runs[run_id] = _ToolRun(block, delegated=True)
                self._update_activity_hint()
                self.activity_logger.info(
                    "agent=%s status=running step=delegation", service.lower()
                )
            else:
                run = self._tool_runs.pop(run_id, None)
                if run is not None:
                    failed = event_type == "on_tool_error"
                    if failed:
                        _LOG.error(
                            "Specialist %s failed: %r",
                            service,
                            data.get("error"),
                        )
                    run.block.finish(success=not failed)
                self._delegations.pop(run_id, None)
                self._update_activity_hint()
            return

        if event_type == "on_tool_start":
            parent = next(
                (
                    self._tool_runs[parent_id].block
                    for parent_id in reversed(parent_ids)
                    if parent_id in self._tool_runs
                    and self._tool_runs[parent_id].delegated
                ),
                None,
            )
            if parent is None:
                parent = next(
                    (
                        block
                        for block in reversed(self._tool_blocks)
                        if block.status == "running" and block.service == service
                    ),
                    None,
                )

            if parent is not None:
                activity = self._format_tool_activity(name, parent.service)
                step_index = parent.add_step(activity)
                self._tool_runs[run_id] = _ToolRun(
                    parent,
                    nested=True,
                    step_index=step_index,
                )
                self.activity_logger.info(
                    "agent=%s status=running step=%s",
                    parent.service.lower(),
                    activity,
                )
            else:
                summary = self._format_tool_activity(name, service)
                block = self._new_tool_block(service, summary)
                await self._append_widget(block)
                step_index = block.add_step(summary)
                self._tool_runs[run_id] = _ToolRun(block, step_index=step_index)
                self.activity_logger.info(
                    "agent=%s status=running step=%s",
                    service.lower(),
                    summary,
                )

            if is_write_tool(name):
                self._write_runs.add(run_id)
            self._write_in_flight = bool(self._write_runs)
            self._update_working_status()
            return

        run = self._tool_runs.pop(run_id, None)
        if run is None:
            return
        failed = event_type == "on_tool_error"
        if failed:
            _LOG.error(
                "Tool call failed: service=%s detail=%r",
                run.block.service,
                data.get("error"),
            )
        summary = self._format_tool_result(
            name,
            run.block.service,
            data.get("output"),
            failed=failed,
        )
        run.block.update_step(run.step_index if run.step_index is not None else -1, summary)
        self.activity_logger.info(
            "agent=%s status=%s step=%s",
            run.block.service.lower(),
            "failed" if failed else "done",
            summary,
        )
        self._write_runs.discard(run_id)
        self._write_in_flight = bool(self._write_runs)
        self._update_working_status()
        if not run.nested:
            run.block.finish(success=not failed)

    async def _stream_assistant_chunk(self, event: dict[str, Any]) -> None:
        metadata = event.get("metadata") or {}
        if metadata.get("subagent") in {"calendar", "tasks"}:
            return
        chunk = (event.get("data") or {}).get("chunk")
        text = self._message_text(getattr(chunk, "content", ""))
        if not text:
            return
        self._streaming_text += text
        if self._streaming_message is None:
            self._streaming_message = await self._add_message(
                "Daymark", self._streaming_text, streaming=True
            )
        else:
            await self._streaming_message.update_content(self._streaming_text)

    async def _invoke_graph(self, value: Any, config: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(self.graph, "astream_events"):
            return await self.graph.ainvoke(value, config=config)

        async for event in self.graph.astream_events(value, config=config, version="v2"):
            await self._record_graph_event(event)

        snapshot = await self.graph.aget_state(config)
        result = dict(snapshot.values)
        interruptions = [
            {"id": getattr(pending, "id", None), "value": pending.value}
            for task in snapshot.tasks
            for pending in getattr(task, "interrupts", ())
        ]
        if interruptions:
            result["__interrupt__"] = interruptions
        return result

    async def _render_new_ai_messages(self, result: dict[str, Any], start: int) -> None:
        messages = result.get("messages", [])[start:]
        assistant_messages = [
            self._message_text(message.content)
            for message in messages
            if isinstance(message, AIMessage) and message.content
        ]
        if self._streaming_message is not None and assistant_messages:
            await self._streaming_message.update_content(assistant_messages[-1])
            self._streaming_message = None
            self._streaming_text = ""
            assistant_messages = assistant_messages[:-1]
        for content in assistant_messages:
            await self._add_message("Daymark", content)

    def _approval_summary(self, details: dict[str, Any]) -> str:
        tool_name = str(details.get("tool_name", "")).lower()
        service = self._service_for_tool(tool_name)
        if service == "Calendar":
            item = "calendar event"
        elif service == "Tasks":
            item = "task"
        else:
            item = "requested item"
        if any(word in tool_name for word in ("delete", "remove")):
            action = "delete"
        elif any(word in tool_name for word in ("update", "edit", "move")):
            action = "update"
        elif any(word in tool_name for word in ("complete", "mark")):
            action = "complete"
        else:
            action = "create"
        arguments = details.get("arguments")
        title = None
        if isinstance(arguments, dict):
            for key in ("title", "summary", "task_title", "name"):
                value = arguments.get(key)
                if isinstance(value, str) and value.strip():
                    candidate = " ".join(self._clean_display_text(value).split())
                    unsafe_path = re.search(
                        r"(?i)(?:client_secret[^ ]*\.json|token[^ ]*\.(?:json|pickle|pkl)|(?:^|\s)/(?:home|users)/)",
                        candidate,
                    )
                    if not unsafe_path:
                        title = candidate[:80]
                    break
        if title:
            return f"{service} wants to {action} a {item} “{title}”."
        return f"{service} wants to {action} a {item}."

    def _show_approval(self, details: dict[str, Any] | None) -> None:
        panel = self.query_one("#approval-prompt", Vertical)
        panel.display = details is not None
        if details is None:
            self.query_one("#approval-title", Static).update("Approval needed")
            return
        total = len(self._pending_approvals)
        title = "Approval needed"
        if total > 1:
            title = f"Approval needed ({self._approval_index + 1}/{total})"
        self.query_one("#approval-title", Static).update(title)
        self.query_one("#approval-details", Static).update(
            self._approval_summary(details)
        )
        self.query_one("#message-input", PromptArea).focus()

    async def on_prompt_submitted(self, event: PromptSubmitted) -> None:
        await self._send_message(event.value)

    async def on_approval_choice(self, event: ApprovalChoice) -> None:
        await self._resolve_approval(approved=event.approved)

    async def on_shortcuts_requested(self, event: ShortcutsRequested) -> None:
        await self._show_help()

    async def _send_message(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if text.startswith("/"):
            await self._handle_command(text)
            return
        if self.graph is None or self._loading or self._busy or self._pending_approval:
            return

        prompt = self.query_one("#message-input", PromptArea)
        prompt.text = ""
        await self._add_message("You", text)
        self.store.update_title_if_new(self.thread_id, text)
        self.store.touch(self.thread_id)
        self._request_revision += 1
        revision = self._request_revision
        self._request_started = time.monotonic()
        self._streaming_message = None
        self._streaming_text = ""
        self._write_runs.clear()
        self._write_in_flight = False
        self._approval_in_progress = False
        self._busy = True
        self._update_working_status()
        self._agent_worker = self.run_worker(
            self._run_request(text, revision),
            name="daymark-request",
            group="agent",
            exclusive=True,
            exit_on_error=False,
        )

    async def _run_request(self, text: str, revision: int) -> None:
        try:
            snapshot = await self.graph.aget_state(self._graph_config())
            if revision != self._request_revision:
                return
            start = len(snapshot.values.get("messages", []))
            with self.monitor.trace(
                session_id=self.thread_id,
                name="chat-turn",
                input_data={"message": text},
            ) as trace:
                result = await self._invoke_graph(
                    {"messages": [HumanMessage(content=text)]},
                    self._graph_config(trace.callbacks),
                )
                if revision != self._request_revision:
                    return
                await self._render_new_ai_messages(result, start)
                await self._handle_result(result)
                trace.update_output(self._trace_output(result, start))
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOG.exception("Daymark request failed")
            if revision == self._request_revision:
                await self._add_message(
                    "Error", "Daymark couldn't complete that request. Details are in logs."
                )
        finally:
            if revision == self._request_revision:
                self._busy = False
                self._write_in_flight = False
                self._update_working_status()
                await self._refresh_history()

    async def _handle_command(self, command: str) -> None:
        name, _, argument = command.partition(" ")
        name = name.lower()
        self.query_one("#message-input", PromptArea).text = ""
        if name == "/help":
            await self._show_help()
        elif name == "/new":
            if self._busy or self._pending_approval:
                await self._add_message(
                    "Error", "Finish the current request before starting a new conversation."
                )
            else:
                await self._new_chat()
        elif name == "/history":
            if argument.strip():
                await self._select_history(argument.strip())
            else:
                await self._show_history()
        else:
            await self._add_message(
                "Error", "Unknown command. Type /help to see available commands."
            )

    async def _show_help(self) -> None:
        await self._add_message(
            "Daymark",
            "**Shortcuts**\n\n"
            "- Enter: send\n"
            "- Shift+Enter: add a line\n"
            "- Esc: interrupt the current request\n"
            "- Ctrl+H or `/history`: browse conversations\n"
            "- Ctrl+N or `/new`: start a new conversation\n"
            "- Ctrl+O: expand or collapse activity details\n"
            "- `/help` or `?`: show shortcuts",
        )

    async def _show_history(self) -> None:
        conversations = self.store.list_conversations()
        self._history_ids = [item.thread_id for item in conversations]
        if not conversations:
            await self._add_message("Daymark", "There are no saved conversations yet.")
            return
        lines = ["**Recent conversations**", ""]
        for index, item in enumerate(conversations[:9], start=1):
            title = self._clean_display_text(item.title).replace("\n", " ")
            lines.append(f"{index}. {title}")
        lines.extend(("", "Use `/history N` to open a conversation."))
        await self._add_message("Daymark", "\n".join(lines))

    async def _select_history(self, value: str) -> None:
        if self._busy or self._pending_approval:
            await self._add_message(
                "Error", "Finish the current request before switching conversations."
            )
            return
        try:
            index = int(value) - 1
        except ValueError:
            await self._add_message("Error", "Use `/history` followed by a list number.")
            return
        if not 0 <= index < min(len(self._history_ids), 9):
            await self._add_message("Error", "That conversation number isn't available.")
            return
        self.thread_id = self._history_ids[index]
        await self._load_conversation()

    def action_toggle_history(self) -> None:
        self.run_worker(self._show_history(), group="history", exit_on_error=False)

    async def action_new_chat(self) -> None:
        await self._new_chat()

    async def _new_chat(self) -> None:
        if self._busy or self._pending_approval:
            return
        self.thread_id = self.store.create()
        await self._refresh_history()
        await self._load_conversation()
        self.query_one("#message-input", PromptArea).focus()

    def action_toggle_details(self) -> None:
        self._activity_expanded = not self._activity_expanded
        for block in self._tool_blocks:
            block.set_expanded(self._activity_expanded)

    def action_interrupt(self) -> None:
        if not self._busy:
            return
        write_was_in_flight = self._write_in_flight
        self._request_revision += 1
        if self._agent_worker is not None and self._agent_worker.is_running:
            self._agent_worker.cancel()
        self._busy = False
        self._write_in_flight = False
        self._write_runs.clear()
        if self._approval_in_progress:
            if write_was_in_flight:
                self._set_pending_approvals([])
            else:
                self._approval_responses = [None] * len(self._pending_approvals)
                self._approval_index = 0
                self._pending_approval = (
                    self._pending_approvals[0][1] if self._pending_approvals else None
                )
                self._show_approval(self._pending_approval)
            self._approval_in_progress = False
        self._update_working_status()
        if write_was_in_flight:
            self.run_worker(
                self._add_message(
                    "Error",
                    "The write outcome is unknown. Check Calendar or Tasks before retrying.",
                ),
                group="interrupt-notice",
                exit_on_error=False,
            )
        else:
            self.run_worker(
                self._add_message("Daymark", "Request interrupted."),
                group="interrupt-notice",
                exit_on_error=False,
            )

    async def _resolve_approval(self, *, approved: bool) -> None:
        if not self._pending_approval or self._busy:
            return
        pending = self._pending_approval
        if not self._pending_approvals:
            self._pending_approvals = [(None, pending)]
            self._approval_responses = [None]
            self._approval_index = 0
        self._approval_responses[self._approval_index] = approved
        service = self._service_for_tool(str(pending.get("tool_name", "")))
        decision = "approved" if approved else "rejected"
        await self._add_message(
            "You",
            f"{'Approved' if approved else 'Declined'} the {service.lower()} action.",
        )
        if self._approval_index + 1 < len(self._pending_approvals):
            self._approval_index += 1
            self._pending_approval = self._pending_approvals[self._approval_index][1]
            self._show_approval(self._pending_approval)
            return
        approvals = self._pending_approvals
        responses = self._approval_responses
        try:
            resume_value = self._approval_resume_value(approvals, responses)
        except ValueError:
            _LOG.exception("Unable to resume Daymark approvals")
            await self._add_message(
                "Error", "Daymark couldn't resume those approvals. Details are in logs."
            )
            return

        self._busy = True
        self._request_started = time.monotonic()
        self._request_revision += 1
        revision = self._request_revision
        self._approval_in_progress = True
        self._write_runs.clear()
        self._write_in_flight = False
        self._update_working_status()
        self._show_approval(None)
        if revision != self._request_revision:
            return
        self._agent_worker = self.run_worker(
            self._continue_approval(approvals, responses, resume_value, revision),
            name="daymark-approval",
            group="agent",
            exclusive=True,
            exit_on_error=False,
        )

    async def _continue_approval(
        self,
        approvals: list[tuple[str | None, dict[str, Any]]],
        responses: list[bool | None],
        resume_value: dict[str, Any],
        revision: int,
    ) -> None:
        if revision != self._request_revision:
            return
        try:
            snapshot = await self.graph.aget_state(self._graph_config())
            if revision != self._request_revision:
                return
            start = len(snapshot.values.get("messages", []))
            with self.monitor.trace(
                session_id=self.thread_id,
                name="human-approval",
                input_data=self._approval_trace_input(approvals, responses),
            ) as trace:
                for (_, pending), response in zip(approvals, responses, strict=True):
                    decision = "approved" if response else "rejected"
                    self.monitor.event(
                        name=f"human-approval-{decision}",
                        input_data={"tool_name": pending.get("tool_name")},
                        metadata={
                            "decision": decision,
                            "argument_keys": sorted(pending.get("arguments", {}).keys()),
                        },
                    )
                result = await self._invoke_graph(
                    Command(resume=resume_value),
                    self._graph_config(trace.callbacks),
                )
                if revision != self._request_revision:
                    return
                await self._render_new_ai_messages(result, start)
                await self._handle_result(result)
                trace.update_output(self._trace_output(result, start))
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOG.exception("Daymark approval response failed")
            if revision == self._request_revision:
                await self._add_message(
                    "Error", "Daymark couldn't finish that response. Details are in logs."
                )
                try:
                    snapshot = await self.graph.aget_state(self._graph_config())
                    self._set_pending_approvals(
                        self._pending_approvals_from_snapshot(snapshot)
                    )
                except Exception:
                    _LOG.exception("Unable to restore the pending approval")
        finally:
            if revision == self._request_revision:
                self._busy = False
                self._write_in_flight = False
                self._approval_in_progress = False
                self._update_working_status()
                self.store.touch(self.thread_id)
                await self._refresh_history()

    async def _handle_result(self, result: dict[str, Any]) -> None:
        interruptions = result.get("__interrupt__", ())
        if not interruptions:
            self._set_pending_approvals([])
            self._approval_in_progress = False
            return
        approvals = self._approval_requests_from_interrupts(interruptions)
        if not approvals:
            await self._add_message(
                "Error", "Daymark paused for an unsupported action. Details are in logs."
            )
            _LOG.error("Daymark returned an unsupported interruption")
            return
        self._set_pending_approvals(approvals)
        for _, pending in approvals:
            self.monitor.event(
                name="human-approval-requested",
                input_data={"tool_name": pending.get("tool_name")},
                metadata={
                    "argument_keys": sorted(pending.get("arguments", {}).keys()),
                },
            )

    @staticmethod
    def _approval_trace_input(
        approvals: list[tuple[str | None, dict[str, Any]]],
        responses: list[bool | None],
    ) -> dict[str, Any]:
        records = [
            {
                "tool_name": pending.get("tool_name"),
                "decision": "approved" if response else "rejected",
            }
            for (_, pending), response in zip(approvals, responses, strict=True)
        ]
        return records[0] if len(records) == 1 else {"approvals": records}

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

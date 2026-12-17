from contextlib import contextmanager

import langfuse
import langfuse.langchain

from tui_ai_agent.config import Settings
from tui_ai_agent.observability import LangfuseMonitor


class FakeObservation:
    def __init__(self) -> None:
        self.output = None

    def update(self, *, output) -> None:
        self.output = output


class FakeLangfuseClient:
    def __init__(self) -> None:
        self.observation = FakeObservation()
        self.events = []

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        yield self.observation

    def create_event(self, **event) -> None:
        self.events.append(event)


def test_langfuse_trace_groups_turn_and_records_approval(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.test")
    client = FakeLangfuseClient()
    monkeypatch.setattr(langfuse, "get_client", lambda: client)
    monkeypatch.setattr(langfuse.langchain, "CallbackHandler", lambda: object())

    settings = Settings(
        database_url=None,
        conversation_db_path=tmp_path / "conversations.sqlite3",
        mcp_servers={},
        model_name="test",
        model_api_key="not-used",
        model_base_url=None,
        langfuse_enabled=True,
    )
    monitor = LangfuseMonitor(settings)

    with monitor.trace(
        session_id="conversation-id",
        name="chat-turn",
        input_data={"message": "Schedule a review"},
    ) as trace:
        trace.update_output({"status": "waiting_for_approval"})
        monitor.event(
            name="human-approval-requested",
            input_data={"tool_name": "calendar_create_event"},
            metadata={"argument_keys": ["title"]},
        )

    assert monitor.enabled
    assert trace.callbacks
    assert client.observation.output == {"status": "waiting_for_approval"}
    assert client.events[0]["name"] == "human-approval-requested"
    assert client.events[0]["metadata"] == {"argument_keys": ["title"]}

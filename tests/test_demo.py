import asyncio

from tui_ai_agent import __main__ as cli
from tui_ai_agent.app import PromptArea, TranscriptMessage
from tui_ai_agent.demo import create_demo_app


def _transcript_text(app) -> str:
    return "\n".join(
        widget.content for widget in app.query(TranscriptMessage)
    )


def _plain(widget) -> str:
    rendered = widget.render()
    return getattr(rendered, "plain", str(rendered))


def test_demo_uses_two_approvals_and_only_synthetic_actions() -> None:
    async def run() -> None:
        app, store = create_demo_app()
        try:
            assert app.monitor.enabled is False
            assert app.mcp_client is None
            assert app.web_search_enabled is False
            assert app.graph.messages == []
            async with app.run_test(size=(120, 40)) as pilot:
                prompt = app.query_one("#message-input", PromptArea)
                prompt.text = "Create a meeting Tuesday at 7 PM and clean the house"
                await pilot.press("enter")
                assert app._agent_worker is not None
                await app._agent_worker.wait()
                assert app._pending_approval["tool_name"] == "google_calendar_create_event"
                assert _plain(app.query_one("#hint")) == (
                    "? for shortcuts · 2 agents active"
                )

                await pilot.press("1")
                assert app._agent_worker is None or not app._agent_worker.is_running
                assert app._pending_approval["tool_name"] == "google_tasks_create_task"
                assert app.graph.approved_actions == []
                assert _plain(app.query_one("#hint")) == (
                    "? for shortcuts · 2 agents active"
                )

                await pilot.press("1")
                assert app._agent_worker is not None
                await app._agent_worker.wait()
                assert app._pending_approval is None
                assert app.graph.approved_actions == [
                    "google_calendar_create_event",
                    "google_tasks_create_task",
                ]
                rendered = _transcript_text(app)
                assert "Both are in." in rendered
                assert "/private/" not in rendered
        finally:
            store.close()

    asyncio.run(run())


def test_demo_cli_skips_dotenv_and_production_startup(monkeypatch) -> None:
    from tui_ai_agent import demo

    async def fake_demo() -> None:
        return None

    def unexpected(*args, **kwargs):
        raise AssertionError("Production startup must not run in demo mode")

    monkeypatch.setattr(demo, "run_demo", fake_demo)
    monkeypatch.setattr(cli, "_configure_logging", unexpected)
    monkeypatch.setattr(cli, "load_dotenv", unexpected)
    monkeypatch.setattr(cli.asyncio, "run", lambda coroutine: coroutine.close())

    cli.main(["--demo"])

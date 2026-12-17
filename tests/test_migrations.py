import asyncio

from tui_ai_agent.migrations import migrate_checkpointer


def test_checkpointer_migration_runs_async_setup() -> None:
    class FakeCheckpointer:
        called = False

        async def setup(self) -> None:
            self.called = True

    checkpointer = FakeCheckpointer()
    asyncio.run(migrate_checkpointer(checkpointer))
    assert checkpointer.called

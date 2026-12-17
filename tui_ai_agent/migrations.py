from __future__ import annotations

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver


async def migrate_checkpointer(checkpointer: AsyncPostgresSaver) -> None:
    """Apply the versioned schema migrations managed by LangGraph."""
    await checkpointer.setup()

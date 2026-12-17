from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from tui_ai_agent.config import Settings


@dataclass
class TraceInvocation:
    callbacks: list[Any]
    observation: Any | None = None

    def update_output(self, output: dict[str, Any]) -> None:
        if self.observation is not None:
            self.observation.update(output=output)


class LangfuseMonitor:
    def __init__(self, settings: Settings) -> None:
        self.enabled = settings.langfuse_configured
        if self.enabled:
            from langfuse import get_client
            from langfuse.langchain import CallbackHandler

            self._client = get_client()
            self._handler = CallbackHandler()
        else:
            self._client = None
            self._handler = None

    @contextmanager
    def trace(
        self,
        *,
        session_id: str,
        name: str,
        input_data: dict[str, Any],
    ) -> Iterator[TraceInvocation]:
        if not self.enabled or self._client is None or self._handler is None:
            yield TraceInvocation(callbacks=[])
            return

        with self._client.start_as_current_observation(
            as_type="span",
            name=name,
            input=input_data,
            metadata={"thread_id": session_id},
        ) as observation:
            from langfuse import propagate_attributes

            with propagate_attributes(
                session_id=session_id,
                trace_name=name,
                tags=["tui", "langgraph"],
            ):
                yield TraceInvocation(
                    callbacks=[self._handler],
                    observation=observation,
                )

    def event(
        self,
        *,
        name: str,
        input_data: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        if self._client is not None:
            self._client.create_event(
                name=name,
                input=input_data,
                metadata=metadata,
            )

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()

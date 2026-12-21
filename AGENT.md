# Agent and project conventions

## Architecture

- Keep UI, agent construction, configuration, local conversation metadata, and
  observability in their existing `tui_ai_agent/` modules.
- Route remote calendar and task operations through configured MCP servers; do
  not add a direct Google API client without changing the product requirements.
- Use LangGraph's PostgreSQL checkpointer for thread state and approval interrupts.
- Apply the checkpointer's upstream migrations through `tui_ai_agent.migrations`.
- Keep every remote write behind the LangGraph human approval interrupt.

## Development

- Use `uv` for dependency and environment management.
- Run `uv run pytest` for tests and `uv run python -m compileall tui_ai_agent`
  for a quick syntax check.
- Never commit `.env`, OAuth client secrets, tokens, or the `.data/` database.
- Keep Langfuse metadata free of message contents and tool argument values.
- Always update the chagelog.md for the new things added

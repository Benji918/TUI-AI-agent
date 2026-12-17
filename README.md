# Daymark

Daymark is a terminal chatbot for keeping up with plans and follow-ups. It uses
LangChain and LangGraph, a Textual interface, Google Calendar and Google Tasks
MCP servers, a PostgreSQL checkpointer, Tavily web search, and optional Langfuse
tracing.

## Features

- Chat naturally and ask the assistant to look up relevant calendar events or tasks.
- Browse prior conversations, start new ones, and resume after restarting the app.
- Persist LangGraph messages, checkpoints, and approval interrupts in PostgreSQL.
- Require approval for Google Calendar and Google Tasks actions before execution.
- Use Tavily web search without approval when `TAVILY_API_KEY` is configured.
- View approval requests in the terminal and approve or reject them explicitly.
- Group Langfuse traces by conversation and record approval requested/approved/rejected
  events when Langfuse is configured.

## Requirements

- Python 3.13+
- [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ and `npx` for the Google MCP servers
- PostgreSQL
- An OpenAI-compatible model API key (or the Alibaba-compatible credentials already
  used in your environment)
- A Google OAuth Desktop app client JSON file with Calendar and Tasks APIs enabled

## Quick start

```bash
uv sync
test -f .env || cp .env.example .env
```

The command above preserves an existing `.env`.

Set `DATABASE_URL`, your model credentials, and the paths to the Google OAuth
client file in `.env`. Tavily is enabled automatically when `TAVILY_API_KEY` is
present. The app also accepts the existing `ALIBABA_API_KEY`, `ALIBABA_API_URL`,
and `ANWSER_MODEL` settings.

Apply LangGraph's checkpointer schema migrations, then start the TUI:

```bash
uv run tui-ai-agent-migrate-checkpointer
uv run tui-ai-agent
# or
uv run python main.py
```

## Google MCP servers

By default, Daymark starts two dedicated local stdio servers:

- [`@cocal/google-calendar-mcp`](https://github.com/nspady/google-calendar-mcp)
- [`@girmmy/google-tasks-mcp-server`](https://github.com/girmmy/google-tasks-mcp-server)

The launch commands and versions are defined in `tui_ai_agent/config.py`. They
both receive the configured local OAuth credentials file; `MCP_SERVERS_JSON`
can override the defaults. The default servers require a Google OAuth **Desktop
app** client JSON file. The file currently present in this workspace is a Web
client credential, which is not the expected format; create/download a Desktop
app OAuth client and set `GOOGLE_OAUTH_CREDENTIALS` and
`GOOGLE_TASKS_CLIENT_SECRET` to its path.

Authorize each server once before using it:

```bash
GOOGLE_OAUTH_CREDENTIALS=/path/to/desktop-client.json \
  npx -y @cocal/google-calendar-mcp@2.8.1 auth
GOOGLE_TASKS_CLIENT_SECRET=/path/to/desktop-client.json \
  npx -y -p @girmmy/google-tasks-mcp-server@1.1.0 google-tasks-mcp-auth
```

Google API consent happens in the browser. Enable the Google Calendar API and
Google Tasks API in the Google Cloud project, and add your account as an OAuth
test user if the consent screen is in testing mode. Calendar and Tasks write
tools are checkpointed at an approval interrupt; Tavily search is read-only and
does not prompt for approval. If a Google MCP server fails to start (for example,
because its Tasks token has not been created yet), Daymark still opens and shows
the failed server and auth guidance; tools from that server will be unavailable
until its OAuth flow completes.

## Persistence

LangGraph checkpoints are stored in the PostgreSQL database configured by
`DATABASE_URL`. `tui-ai-agent-migrate-checkpointer` calls the official
`AsyncPostgresSaver.setup()` migrations; the checkpointer library owns the schema
and migration versioning. The app also runs this idempotent setup on startup.
The migration command can be run again safely after package upgrades.

The local conversation list and display titles remain in
`.data/conversations.sqlite3`, configurable with `CONVERSATION_DB_PATH`. Use the
History button (or `Ctrl+H`) to switch conversations; use New chat (or `Ctrl+N`)
to begin another thread. A pending approval is restored when its conversation is
opened again.

Set `LANGGRAPH_STRICT_MSGPACK=true` to restrict checkpoint deserialization; Daymark
enables it by default.

## Langfuse monitoring

Langfuse is enabled when `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and
`LANGFUSE_BASE_URL` (or `LANGFUSE_HOST`) are present. The app attaches the
Langfuse LangChain callback handler to each graph invocation and uses the
conversation thread ID as `session_id`. Each user turn and approval continuation
is a trace, so the Langfuse Sessions view groups the full conversation.

The trace records explicit `human-approval-requested`,
`human-approval-approved`, and `human-approval-rejected` events. These events
include the tool name and argument field names, but not argument values. The
LangChain callback handler can capture prompts, model output, and tool inputs;
review your Langfuse data-handling requirements before enabling tracing for
personal calendar or task data. Set `LANGFUSE_ENABLED=false` to disable it.

## Interface

- **History** toggles the conversation list.
- **New chat** creates a persisted thread.
- **Approve / Reject** only appear when a write tool requests approval.
- **Enter** sends a message; **Ctrl+H**, **Ctrl+N**, and **Ctrl+Q** toggle history,
  start a chat, and quit.

## Development

```bash
uv run pytest
uv run python -m compileall tui_ai_agent
```

See [AGENT.md](AGENT.md) for project structure and contribution conventions.
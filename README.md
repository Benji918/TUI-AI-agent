# Daymark

Daymark is a terminal chatbot for keeping up with plans and follow-ups. It uses
LangChain and LangGraph, a Textual interface, Google Calendar and Google Tasks
MCP servers, a PostgreSQL checkpointer, Tavily web search, and optional Langfuse
tracing.

![Daymark demo](demo/demo.gif)

Run `uv run main.py --demo` to explore an offline demo with synthetic data.

[![GitHub stars](https://img.shields.io/github/stars/Benji918/TUI-AI-agent?style=social)](https://github.com/Benji918/TUI-AI-agent/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/Benji918/TUI-AI-agent)](https://github.com/Benji918/TUI-AI-agent/fork)
[![GitHub issues](https://img.shields.io/github/issues/Benji918/TUI-AI-agent)](https://github.com/Benji918/TUI-AI-agent/issues)
[![GitHub pull requests](https://img.shields.io/github/issues-pr/Benji918/TUI-AI-agent)](https://github.com/Benji918/TUI-AI-agent/pulls)
[![Last commit](https://img.shields.io/github/last-commit/Benji918/TUI-AI-agent)](https://github.com/Benji918/TUI-AI-agent/commits)

**Built with**
[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-package%20management-DE5FE9)](https://docs.astral.sh/uv/)
[![Textual](https://img.shields.io/badge/Textual-terminal%20UI-5E5E5E)](https://textual.textualize.io/)
[![LangChain](https://img.shields.io/badge/LangChain-agent%20framework-1C3C3C)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-agent%20orchestration-1C3C3C)](https://www.langchain.com/langgraph)
[![MCP](https://img.shields.io/badge/MCP-tool%20integration-6B4FBB)](https://modelcontextprotocol.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-checkpoint%20storage-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Tavily](https://img.shields.io/badge/Tavily-web%20search-168C83)](https://docs.tavily.com/)
[![Langfuse](https://img.shields.io/badge/Langfuse-observability-6E56CF)](https://langfuse.com/)
[![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)

## 📚 Table of contents

- [Features](#features)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Google MCP servers](#google-mcp-servers)
- [API reference](#api-reference)
- [Persistence](#persistence)
- [Langfuse monitoring](#langfuse-monitoring)
- [Interface](#interface)
- [Development](#development)
- [Contributing](#contributing)
- [License](#license)
- [Values to fill in](#values-to-fill-in)

<a id="features"></a>
## ✨ Features

- Chat naturally and ask the assistant to look up relevant calendar events or tasks.
- Run mixed Calendar and Tasks requests through parallel specialists when both are connected.
- Browse prior conversations, start new ones, and resume after restarting the app.
- Persist LangGraph messages, checkpoints, and approval interrupts in PostgreSQL.
- Require approval for Google Calendar and Google Tasks actions before execution.
- Use Tavily web search without approval when `TAVILY_API_KEY` is configured.
- View approval requests in the terminal and approve or reject them explicitly.
- Group Langfuse traces by conversation and record approval requested, approved, and
  rejected events when Langfuse is configured.

<a id="requirements"></a>
## 📋 Requirements

- Python 3.13+
- [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ and `npx` for the Google MCP servers
- PostgreSQL
- An OpenAI-compatible model API key (or Alibaba-compatible credentials)
- A Google OAuth Desktop app client JSON file with Calendar and Tasks APIs enabled

<a id="quick-start"></a>
## 🚀 Quick start

```bash
git clone https://github.com/Benji918/TUI-AI-agent.git
cd TUI-AI-agent
uv sync
test -f .env || cp .env.example .env
```

The copy command preserves an existing `.env`. Configure the required model and
PostgreSQL settings, then set the Google OAuth client file paths. See
[Configuration](#configuration) and [Google MCP servers](#google-mcp-servers).

Apply the LangGraph checkpointer schema migrations, then start the TUI:

```bash
uv run tui-ai-agent-migrate-checkpointer
uv run tui-ai-agent
# or
uv run python main.py
```

<a id="configuration"></a>
## ⚙️ Configuration

Set these variables in `.env`. Do not commit `.env`, OAuth client files, or OAuth
tokens.

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | PostgreSQL connection string for LangGraph checkpoints; required. |
| `OPENAI_API_KEY` | API key for the configured OpenAI-compatible model. `ALIBABA_API_KEY` is also supported. |
| `MODEL_NAME` | Model name; defaults to `gpt-4o-mini`. `ANSWER_MODEL`, the legacy misspelling `ANWSER_MODEL`, and `OPENAI_MODEL` are also accepted. |
| `OPENAI_BASE_URL` | Optional OpenAI-compatible API URL. `ALIBABA_API_URL` is also supported. |
| `GOOGLE_OAUTH_CREDENTIALS` | Path to the Google OAuth Desktop client JSON for Calendar. |
| `GOOGLE_TASKS_CLIENT_SECRET` | Path to the Google OAuth Desktop client JSON for Tasks. |
| `MCP_SERVERS_JSON` | Optional JSON object that replaces the default MCP server configuration. |
| `CONVERSATION_DB_PATH` | Local conversation list and title database; defaults to `.data/conversations.sqlite3`. |
| `TAVILY_API_KEY` | Optional; enables Tavily web search when set. |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Langfuse project credentials. |
| `LANGFUSE_BASE_URL` or `LANGFUSE_HOST` | Langfuse server URL. |
| `LANGFUSE_ENABLED` | Set to `false` to disable Langfuse. |
| `LANGGRAPH_STRICT_MSGPACK` | Restricts checkpoint deserialization; enabled by the app by default. |

The application loads `.env` at startup. The template is available at
[`.env.example`](.env.example).

<a id="google-mcp-servers"></a>
## 🔌 Google MCP servers

By default, Daymark starts two dedicated local stdio servers:

- [`@cocal/google-calendar-mcp`](https://github.com/nspady/google-calendar-mcp)
- [`@girmmy/google-tasks-mcp-server`](https://github.com/girmmy/google-tasks-mcp-server)

The launch commands and versions are defined in `tui_ai_agent/config.py`.
`MCP_SERVERS_JSON` can override the defaults. Both servers require a Google OAuth
**Desktop app** client JSON file. Set `GOOGLE_OAUTH_CREDENTIALS` and
`GOOGLE_TASKS_CLIENT_SECRET` to the appropriate credential file path.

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
does not prompt for approval.

If a Google MCP server fails to start (for example, because its OAuth token has
not been created yet), Daymark still opens and shows the failed server and
authentication guidance. Tools from that server remain unavailable until its
authorization issue is resolved.

<a id="api-reference"></a>
## 📖 API reference

Daymark is a terminal application; it does not expose a separate HTTP API. The
available MCP tool names and schemas are loaded from the configured servers at
startup, so they depend on the MCP server versions and configuration.

| Entry point | Description |
| --- | --- |
| `tui-ai-agent` | Starts the Textual chatbot. |
| `tui-ai-agent-migrate-checkpointer` | Applies the LangGraph PostgreSQL checkpointer setup. |
| Google Calendar MCP server | Supplies Calendar tools; remote write actions require human approval. |
| Google Tasks MCP server | Supplies Tasks tools; remote write actions require human approval. |
| Tavily | Adds web search when `TAVILY_API_KEY` is configured; search does not require approval. |

For the MCP server-specific tool schemas and behavior, see the linked server
projects above. Do not rely on tool names remaining identical across server
versions.

<a id="persistence"></a>
## 🗄️ Persistence

LangGraph checkpoints are stored in the PostgreSQL database configured by
`DATABASE_URL`. `tui-ai-agent-migrate-checkpointer` calls the official
`AsyncPostgresSaver.setup()` migrations; the checkpointer library owns the schema
and migration versioning. The app also runs this idempotent setup on startup.
The migration command can be run again safely after package upgrades.

The local conversation list and display titles remain in
`.data/conversations.sqlite3`, configurable with `CONVERSATION_DB_PATH`. Use
`/history` or `Ctrl+H` to list conversations and `/history N` to open one. Use
`/new` or `Ctrl+N` to begin another thread. A pending approval is restored when
its conversation is opened again.

Set `LANGGRAPH_STRICT_MSGPACK=true` to restrict checkpoint deserialization;
Daymark enables it by default.

<a id="langfuse-monitoring"></a>
## 🔭 Langfuse monitoring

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

<a id="interface"></a>
## 🖥️ Interface

- **`/history`** (or **Ctrl+H**) lists saved conversations; use `/history N` to open one.
- The single-column transcript shows Markdown replies and compact, collapsible
  specialist/tool activity. Press **Ctrl+O** to expand or collapse activity details.
- The shortcut hint shows how many specialist agents are currently active.
- The TUI opens before database and MCP initialization; chat input becomes available
  when the agent is ready.
- Every Calendar or Tasks write still requires explicit approval; **1** approves
  the pending action and **2** rejects it.
- **Enter** sends and **Shift+Enter** adds a line. **Esc** interrupts the current
  request; if a write was already running, check Calendar or Tasks before retrying.
- Type **`/help`** or **`?`** on an empty prompt for shortcuts. **Ctrl+H**, **Ctrl+N**,
  and **Ctrl+Q** list history, start a chat, and quit.
- Python logs, warnings, Langfuse messages, activity, and each MCP server's stderr
  are written under `~/.daymark/logs/`. MCP protocol stdout is left untouched, and
  diagnostic details are not rendered in the TUI.

<a id="development"></a>
## 🧪 Development

```bash
uv sync
uv run pytest
uv run python -m compileall tui_ai_agent
```

See [AGENT.md](AGENT.md) for project structure and agent-specific conventions.
See [CONTRIBUTING.md](CONTRIBUTING.md) for contributor setup and pull request
guidance. The project history is summarized in [CHANGELOG.md](CHANGELOG.md).

<a id="contributing"></a>
## 🤝 Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) before
opening a pull request.



# Contributing

Thanks for contributing to Daymark. This guide covers the project setup, checks,
and conventions for proposed changes.

## Development setup

Requirements:

- Python 3.13+
- [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ and `npx` when testing the Google MCP integrations
- PostgreSQL when testing the PostgreSQL-backed application runtime

Set up the Python environment and local configuration:

```bash
uv sync
test -f .env || cp .env.example .env
```

Configure `.env` before running the application. Do not commit `.env`, OAuth
client files, tokens, database files, or other credentials.

## Branch and commit conventions

Create a focused branch from the default branch. Use a descriptive prefix and
short kebab-case name, for example:

- `feature/calendar-timezone-display`
- `fix/oauth-startup-error`
- `docs/setup-instructions`

Use a conventional commit prefix where practical, following the style already
present in the repository history: `feat:`, `fix:`, `docs:`, `test:`, or
`chore:`.

## Tests and checks

Run the test suite and syntax check before opening a pull request:

```bash
uv run pytest
uv run python -m compileall tui_ai_agent
```

If a change affects startup or configuration, also verify the relevant command
or configuration path locally. Do not include real credentials in tests,
fixtures, screenshots, logs, or pull request descriptions.

## Pull requests

- Keep each pull request focused and describe the user-facing change.
- Explain relevant design choices and note any configuration or documentation
  changes.
- Report the tests and checks you ran, including any that could not be run.
- Link related issues when applicable.
- Do not claim that external Google, PostgreSQL, Tavily, or Langfuse integrations
  were tested unless they were actually exercised.

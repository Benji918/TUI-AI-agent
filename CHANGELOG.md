# Changelog

All notable changes to this project are documented here. This changelog follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries below were
reconstructed from the available Git history through commit `6f217b4`; no
versioned release is implied.

## [Unreleased]

### Added

- Initial agent and project guidance, environment template, and ignore rules.
- Python package metadata, dependency lockfile, and command-line entry points.
- Tests covering agent approval behavior, the Textual app, configuration,
  checkpointer migrations, observability, and conversation storage.
- Modular Textual chatbot with Google Calendar and Google Tasks MCP integrations,
  PostgreSQL checkpoint persistence, approval interrupts, Tavily web search, and
  optional Langfuse monitoring.
- Project README and application startup and migration documentation.
- Parallel Calendar and Tasks specialists for mixed requests, with agent activity
    and MCP server diagnostics logged outside the Textual interface.
- Structured coordinator and specialist activity tabs, cleaner Markdown replies,
    and a more readable terminal workspace.
- TUI now opens before background database/agent initialization; Calendar and Tasks
    tool discovery runs concurrently.

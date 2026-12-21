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
- Fake-agent Textual pilot coverage and 80x24/160x45 screenshots for startup, idle,
  parallel activity, approval, error, and expanded output.

### Changed

- Replaced the tabbed workspace and button-based composer with a responsive,
  single-column Daymark transcript, multiline prompt, slash commands, and compact,
  collapsible specialist activity.
- Kept explicit approval for every Calendar and Tasks write; cancellation reports
  an unknown outcome when a write may already be in flight.

### Fixed

- Redirected each MCP server's stderr to its own file under `~/.daymark/logs/`
  without touching protocol stdout or Textual's stderr.
- Routed Python logs, warnings, Langfuse diagnostics, and activity to files, and
  replaced raw startup and request errors in the TUI with safe, concise messages.
- Ignored client-secret and token files so credentials are not tracked by Git.

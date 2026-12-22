from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import interrupt

from tui_ai_agent.config import Settings


_LOG = logging.getLogger(__name__)


SYSTEM_PROMPT = """\
You are a thoughtful personal assistant in a terminal chat.
Use web search for current or changing public information, without asking for approval.
Classify every request by the work it requires. If it needs calendar work and task-list
work and both specialists are available, call `calendar_and_tasks_agent` once with
both `calendar_query` and `tasks_query`. It runs both specialists in parallel. For a
single-domain request, provide only that domain's query. Do not split mixed requests
across separate calls.
When the user mentions plans, deadlines, meetings, or follow-ups, suggest a calendar
event or task when useful, and ask concise follow-up questions if required details
are missing. Use read-only tools to answer questions about existing events or tasks.
Every Google Calendar or Google Tasks write requires a human approval gate. Do not
claim a change happened until the tool confirms it after approval. If the required
MCP tools are not connected, explain that clearly and offer to help draft the details.
When reporting both domains, use short Calendar and Tasks headings with clear outcomes.
Use concise Markdown, never raw JSON or tool payloads. Be friendly and explicit about
dates and time zones.
"""

_SPECIALISTS = {
    "google_calendar": (
        "calendar_agent",
        "You are the Google Calendar specialist. Use only your calendar tools. "
        "Report relevant event details clearly, including dates and time zones.",
        "Use for calendar event lookups and changes. For a request that also needs "
        "task-list work, call this together with tasks_agent in the same turn.",
    ),
    "google_tasks": (
        "tasks_agent",
        "You are the Google Tasks specialist. Use only your task tools. "
        "Report relevant task details clearly, including due dates when available.",
        "Use for task-list lookups and changes. For a request that also needs "
        "calendar work, call this together with calendar_agent in the same turn.",
    ),
}

_WRITE_ACTIONS = {
    "add",
    "append",
    "complete",
    "create",
    "delete",
    "edit",
    "insert",
    "mark",
    "move",
    "remove",
    "set",
    "update",
    "write",
}
_READ_ACTIONS = {
    "available",
    "browse",
    "check",
    "count",
    "describe",
    "exists",
    "fetch",
    "find",
    "freebusy",
    "get",
    "history",
    "list",
    "lookup",
    "query",
    "read",
    "retrieve",
    "search",
    "show",
    "view",
}


def is_write_tool(tool_name: str) -> bool:
    normalized_name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", tool_name)
    actions = set(re.findall(r"[a-z0-9]+", normalized_name.lower()))
    if _WRITE_ACTIONS.intersection(actions):
        return True
    return not bool(_READ_ACTIONS.intersection(actions))


def _approval_guard(tool: BaseTool) -> StructuredTool:
    async def call_after_approval(**arguments: Any) -> Any:
        decision = interrupt(
            {
                "kind": "tool_approval",
                "tool_name": tool.name,
                "description": tool.description,
                "arguments": arguments,
            }
        )
        if not isinstance(decision, dict) or decision.get("approved") is not True:
            return f"The user rejected the requested action for {tool.name}."
        return await tool.ainvoke(arguments)

    return StructuredTool.from_function(
        coroutine=call_after_approval,
        name=tool.name,
        description=f"{tool.description}\nRequires explicit human approval before execution.",
        args_schema=tool.args_schema,
    )


def _mcp_connections_with_file_logs(
    connections: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    log_dir = Path.home() / ".daymark" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logged_connections: dict[str, dict[str, Any]] = {}
    for server_name, connection in connections.items():
        logged = dict(connection)
        if logged.get("transport") == "stdio":
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", server_name).strip("-.")
            if not safe_name or safe_name != server_name:
                suffix = hashlib.sha256(server_name.encode("utf-8")).hexdigest()[:8]
                safe_name = f"{safe_name or 'mcp'}-{suffix}"
            command = str(logged["command"])
            arguments = list(logged.get("args", []))
            log_file = f"{safe_name}.log"
            logged["command"] = "bash"
            logged["args"] = [
                "-c",
                f'exec "$0" "$@" 2>>"$HOME/.daymark/logs/{log_file}"',
                command,
                *arguments,
            ]
        logged_connections[server_name] = logged
    return logged_connections


async def load_mcp_tools(
    client: MultiServerMCPClient,
    server_names: list[str],
) -> tuple[list[BaseTool], dict[str, str]]:
    tools_by_server, failures = await _load_mcp_tools_by_server(client, server_names)
    tools = [tool for server_tools in tools_by_server.values() for tool in server_tools]
    return tools, failures


async def _load_mcp_tools_by_server(
    client: MultiServerMCPClient,
    server_names: list[str],
) -> tuple[dict[str, list[BaseTool]], dict[str, str]]:
    tools_by_server: dict[str, list[BaseTool]] = {}
    failures: dict[str, str] = {}

    async def load_server(
        server_name: str,
    ) -> tuple[str, list[BaseTool], str | None]:
        try:
            server_tools = await client.get_tools(server_name=server_name)
            return server_name, server_tools, None
        except Exception:
            _LOG.exception("MCP server %s failed to initialize", server_name)
            summary = "Connection failed. Details are in logs."
            if server_name == "google_tasks":
                summary += " Complete the one-time Google Tasks OAuth step in README.md."
            return server_name, [], summary

    results = await asyncio.gather(*(load_server(name) for name in server_names))
    for server_name, server_tools, failure in results:
        tools_by_server[server_name] = server_tools
        if failure is not None:
            failures[server_name] = failure
    return tools_by_server, failures


def _subagent_tool(name: str, description: str, agent: Any) -> BaseTool:
    @tool(name, description=description)
    async def invoke_subagent(query: str, config: RunnableConfig) -> str:
        metadata = dict(config.get("metadata", {}))
        metadata["subagent"] = name.removesuffix("_agent")
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=query)]},
            config={**config, "metadata": metadata},
        )
        messages = result.get("messages", [])
        return str(messages[-1].content) if messages else "The specialist returned no response."

    return invoke_subagent


def _parallel_specialists_tool(
    calendar_agent: BaseTool,
    tasks_agent: BaseTool,
) -> BaseTool:
    @tool(
        "calendar_and_tasks_agent",
        description=(
            "Use for Calendar and/or Tasks work. For mixed requests, provide both "
            "calendar_query and tasks_query in one call; those specialists run in parallel. "
            "For single-domain work, provide only that domain's query."
        ),
    )
    async def invoke_parallel_specialists(
        config: RunnableConfig,
        calendar_query: str | None = None,
        tasks_query: str | None = None,
    ) -> str:
        selected = [
            (name, agent, query)
            for name, agent, query in (
                ("Calendar", calendar_agent, calendar_query),
                ("Tasks", tasks_agent, tasks_query),
            )
            if query and query.strip()
        ]
        if not selected:
            raise ValueError("Provide a Calendar query, a Tasks query, or both.")

        calls = [
            agent.ainvoke({"query": query}, config=config)
            for _, agent, query in selected
        ]
        if len(calls) == 2:
            results = await asyncio.gather(*calls)
        else:
            results = [await calls[0]]
        return "\n".join(
            f"{name}: {result}" for (name, _, _), result in zip(selected, results, strict=True)
        )

    return invoke_parallel_specialists


async def build_agent(
    settings: Settings,
    checkpointer: BaseCheckpointSaver,
) -> tuple[Any, MultiServerMCPClient, int, dict[str, str], bool]:
    if not settings.model_api_key:
        raise ValueError(
            "No model API key was found. Set OPENAI_API_KEY or ALIBABA_API_KEY in .env."
        )

    model = ChatOpenAI(
        model=settings.model_name,
        api_key=settings.model_api_key,
        base_url=settings.model_base_url,
    )
    client = MultiServerMCPClient(
        _mcp_connections_with_file_logs(settings.mcp_servers),
        tool_name_prefix=True,
    )
    tools_by_server, mcp_failures = await _load_mcp_tools_by_server(
        client,
        list(settings.mcp_servers),
    )
    mcp_tools = [tool for server_tools in tools_by_server.values() for tool in server_tools]
    guarded_by_server = {
        server_name: [
            _approval_guard(tool) if is_write_tool(tool.name) else tool
            for tool in server_tools
        ]
        for server_name, server_tools in tools_by_server.items()
    }
    tools: list[BaseTool] = []
    specialist_tools: dict[str, BaseTool] = {}
    for server_name, (agent_name, prompt, description) in _SPECIALISTS.items():
        server_tools = guarded_by_server.pop(server_name, [])
        if not server_tools:
            continue
        specialist = create_agent(model, server_tools, system_prompt=prompt, name=agent_name)
        specialist_tool = _subagent_tool(
            agent_name,
            description,
            specialist,
        )
        specialist_tools[agent_name] = specialist_tool
    if {"calendar_agent", "tasks_agent"} <= specialist_tools.keys():
        tools.append(
            _parallel_specialists_tool(
                specialist_tools["calendar_agent"],
                specialist_tools["tasks_agent"],
            )
        )
    else:
        tools.extend(specialist_tools.values())
    tools.extend(tool for server_tools in guarded_by_server.values() for tool in server_tools)
    if settings.tavily_api_key:
        from langchain_tavily import TavilySearch

        tools.append(
            TavilySearch(
                name="tavily_web_search",
                max_results=5,
                search_depth="basic",
                include_answer="basic",
            )
        )
    graph = create_agent(
        model,
        tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        name="personal-assistant",
    )
    return graph, client, len(mcp_tools), mcp_failures, settings.tavily_api_key is not None

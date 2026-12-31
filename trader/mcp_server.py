"""
The desk's tools as an MCP server, for Claude Code and other MCP clients.

    python -m trader.mcp_server        # speaks MCP on stdin and stdout; clients start it

.mcp.json registers it for Claude Code in this project as "trader". The tools are the
copilot's (trader.tools): they read, test, set alerts and file proposals, which a person
approves in the desk. None of them sends an order.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from trader import config, tools

INSTRUCTIONS = ("Market data, scans, backtests, options and trade proposals from the user's own trading desk. "
                "Proposals wait for the user in the desk (python -m trader.desk); nothing here sends an order. "
                "Conditions use the desk's study language: python -m trader.backtest --studies prints it.")


def build(desk: tools.Desk) -> Server:
    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=t.name, description=t.description, input_schema=t.schema,
                       annotations=types.ToolAnnotations(read_only_hint=not t.acts, destructive_hint=False))
            for t in tools.TOOLS.values()])

    async def call_tool(ctx: Any, params: Any) -> types.CallToolResult:
        text, failed = await asyncio.to_thread(tools.call, desk, params.name, params.arguments or {})
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=failed)

    return Server("trader", instructions=INSTRUCTIONS, on_list_tools=list_tools, on_call_tool=call_tool)


async def serve() -> None:
    server = build(tools.Desk.open(author="claude code"))
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> int:
    config.load_env()
    # stdout carries the protocol, so nothing else may write to it.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    asyncio.run(serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

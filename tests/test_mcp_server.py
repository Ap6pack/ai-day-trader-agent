"""Drives the MCP server as Claude Code does: a child process on stdin and stdout."""

import asyncio
import json
import os
import sys

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

from trader import config, tools  # noqa: E402


def test_a_client_can_list_and_call_the_tools(tmp_path):
    async def session():
        env = {"PATH": os.environ["PATH"], "DESK_DEMO_MODE": "true", "TRADER_JOURNAL_PATH": str(tmp_path / "j.db")}
        server = StdioServerParameters(command=sys.executable, args=["-m", "trader.mcp_server"], env=env, cwd=str(config.PROJECT_ROOT))
        async with stdio_client(server) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            listed = (await client.list_tools()).tools
            assert {t.name for t in listed} == set(tools.TOOLS)
            acting = {t.name for t in listed if not t.annotations.read_only_hint}
            assert acting == {"propose_order", "propose_options", "create_alert", "halt_trading"}
            good = await client.call_tool("get_quotes", {"symbols": ["nvda"]})
            assert not good.is_error and json.loads(good.content[0].text)["quotes"]["NVDA"]["last"] > 0
            bad = await client.call_tool("get_quotes", {"symbols": "nvda"})
            assert bad.is_error and "Invalid input" in bad.content[0].text
            filed = await client.call_tool("propose_order", {
                "ticket": {"symbol": "NVDA", "side": "buy", "qty": 1}, "thesis": "only testing the path", "confidence": 0.5,
                "destination": "default"})
            assert json.loads(filed.content[0].text)["status"] == "waiting for the user"

    asyncio.run(asyncio.wait_for(session(), 60))

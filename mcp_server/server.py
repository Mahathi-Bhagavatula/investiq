"""MCP server setup — creates an in-process MCP server via create_sdk_mcp_server.

Tools are jurisdiction-aware: they route to India or US data sources
based on the resolved entity_id passed in the tool call context.
"""

from __future__ import annotations

from typing import Any

from claude_agent_sdk import create_sdk_mcp_server

from mcp_server.tools import (
    calculate_metrics,
    fetch_filings,
    fetch_financials,
    fetch_india_specific,
    fetch_management_commentary,
    fetch_peers,
    lookup_company,
    search_corpus,
    search_news,
)


def create_investiq_mcp_server() -> Any:
    """Create and return the in-process MCP server with all 9 InvestIQ tools.

    Usage with the Claude Agent SDK:

        from mcp_server.server import create_investiq_mcp_server

        server = create_investiq_mcp_server()
        options = ClaudeAgentOptions(
            model="claude-sonnet-4-5-20250514",
            mcp_servers={"investiq": server},
            ...
        )
    """
    return create_sdk_mcp_server(
        name="investiq",
        version="0.1.0",
        tools=[
            lookup_company.lookup_company,
            fetch_filings.fetch_filings,
            fetch_financials.fetch_financials,
            fetch_peers.fetch_peers,
            search_news.search_news,
            fetch_management_commentary.fetch_management_commentary,
            fetch_india_specific.fetch_india_specific,
            calculate_metrics.calculate_metrics,
            search_corpus.search_corpus,
        ],
    )

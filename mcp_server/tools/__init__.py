"""MCP tools — each tool in its own file for clarity."""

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

__all__ = [
    "calculate_metrics",
    "fetch_filings",
    "fetch_financials",
    "fetch_india_specific",
    "fetch_management_commentary",
    "fetch_peers",
    "lookup_company",
    "search_corpus",
    "search_news",
]

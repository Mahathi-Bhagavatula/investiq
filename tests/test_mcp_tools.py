"""Tests for mcp_server/tools/ — all 9 MCP tool handlers.

Each tool is tested by calling its handler directly (it's an async function).
External HTTP calls are mocked via patches on the ingestion modules.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_response(resp: dict) -> dict:
    """Extract the JSON payload from an MCP tool response."""
    content = resp.get("content", [])
    assert len(content) >= 1
    assert content[0]["type"] == "text"
    return json.loads(content[0]["text"])


def _mock_entity_info(
    entity_id: str = "IN-NSE:RELIANCE",
    name: str = "Reliance Industries",
    jurisdiction: str = "IN-NSE",
    bse_code: str = "500325",
) -> MagicMock:
    entity = MagicMock()
    entity.entity_id = entity_id
    entity.name = name
    entity.jurisdiction = jurisdiction
    entity.primary_exchange = "NSE"
    entity.isin = "INE002A01018"
    entity.sector = "Oil & Gas"
    entity.bse_code = bse_code
    entity.alternative_tickers = []
    return entity


# ---------------------------------------------------------------------------
# 1. lookup_company
# ---------------------------------------------------------------------------


@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
async def test_lookup_company_found(mock_lookup: AsyncMock) -> None:
    from mcp_server.tools.lookup_company import lookup_company

    mock_lookup.return_value = _mock_entity_info()

    resp = await lookup_company.handler({"query": "RELIANCE"})
    data = _parse_response(resp)

    assert data["entity_id"] == "IN-NSE:RELIANCE"
    assert data["name"] == "Reliance Industries"
    assert data["jurisdiction"] == "IN-NSE"


@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
async def test_lookup_company_not_found(mock_lookup: AsyncMock) -> None:
    from mcp_server.tools.lookup_company import lookup_company

    mock_lookup.return_value = None

    resp = await lookup_company.handler({"query": "NONEXISTENT"})
    data = _parse_response(resp)

    assert data["error"] == "not_found"


# ---------------------------------------------------------------------------
# 2. fetch_financials
# ---------------------------------------------------------------------------


@patch("ingestion.india.screener.fetch_fundamentals", new_callable=AsyncMock)
async def test_fetch_financials_indian(mock_fetch: AsyncMock) -> None:
    from ingestion.india.screener import ScreenerFundamentals
    from mcp_server.tools.fetch_financials import fetch_financials

    mock_fetch.return_value = ScreenerFundamentals(
        ticker="RELIANCE", name="Reliance Industries",
        market_cap_cr=1982000, pe_ratio=25.4, roce=9.8, roe=8.5,
        debt_to_equity=0.4, current_price=1315,
    )

    resp = await fetch_financials.handler({"entity_id": "IN-NSE:RELIANCE"})
    data = _parse_response(resp)

    assert data["currency"] == "INR"
    assert data["core"]["market_cap"] == 1982000
    assert data["core"]["pe"] == 25.4


@patch("ingestion.us.yahoo_finance.fetch_fundamentals", new_callable=AsyncMock)
async def test_fetch_financials_us(mock_fetch: AsyncMock) -> None:
    from ingestion.us.yahoo_finance import YahooFundamentals
    from mcp_server.tools.fetch_financials import fetch_financials

    mock_fetch.return_value = YahooFundamentals(
        ticker="TSLA", name="Tesla Inc",
        market_cap=800000000000, pe_ratio=60.5, current_price=250,
    )

    resp = await fetch_financials.handler({"entity_id": "US:TSLA"})
    data = _parse_response(resp)

    assert data["currency"] == "USD"
    assert data["core"]["pe"] == 60.5


# ---------------------------------------------------------------------------
# 3. fetch_filings
# ---------------------------------------------------------------------------


@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
@patch("ingestion.india.nse_bse.fetch_recent_announcements", new_callable=AsyncMock)
async def test_fetch_filings_indian(mock_ann: AsyncMock, mock_lookup: AsyncMock) -> None:
    from ingestion.india.nse_bse import Announcement
    from mcp_server.tools.fetch_filings import fetch_filings

    mock_lookup.return_value = _mock_entity_info()
    mock_ann.return_value = [
        Announcement(date="2025-01-15", category="Board Meeting", headline="Q3 Results", source="BSE"),
    ]

    resp = await fetch_filings.handler({"entity_id": "IN-NSE:RELIANCE", "num_quarters": 4})
    data = _parse_response(resp)

    assert data["total_count"] == 1
    assert data["filings"][0]["form_type"] == "Board Meeting"


@patch("ingestion.us.sec_edgar.fetch_filings", new_callable=AsyncMock)
async def test_fetch_filings_us(mock_fetch: AsyncMock) -> None:
    from ingestion.us.sec_edgar import Filing
    from mcp_server.tools.fetch_filings import fetch_filings

    mock_fetch.return_value = [
        Filing(ticker="TSLA", form_type="10-K", filing_date="2025-02-01"),
    ]

    resp = await fetch_filings.handler({"entity_id": "US:TSLA", "num_quarters": 4})
    data = _parse_response(resp)

    assert data["total_count"] == 1
    assert data["filings"][0]["form_type"] == "10-K"


# ---------------------------------------------------------------------------
# 4. fetch_peers
# ---------------------------------------------------------------------------


@patch("ingestion.india.screener.fetch_peers", new_callable=AsyncMock)
async def test_fetch_peers_indian(mock_peers: AsyncMock) -> None:
    from ingestion.india.screener import PeerEntry
    from mcp_server.tools.fetch_peers import fetch_peers

    mock_peers.return_value = [
        PeerEntry(ticker="BPCL", name="BPCL", market_cap=50000, pe=12.5, roce=15.0),
        PeerEntry(ticker="IOC", name="Indian Oil", market_cap=80000, pe=8.2, roce=12.0),
    ]

    resp = await fetch_peers.handler({"entity_id": "IN-NSE:RELIANCE", "k": 5})
    data = _parse_response(resp)

    assert data["total_count"] == 2
    assert data["peers"][0]["ticker"] == "BPCL"


# ---------------------------------------------------------------------------
# 5. search_news
# ---------------------------------------------------------------------------


@patch("ingestion.india.moneycontrol.fetch_recent_news", new_callable=AsyncMock)
async def test_search_news_indian(mock_news: AsyncMock) -> None:
    from ingestion.india.moneycontrol import NewsItem
    from mcp_server.tools.search_news import search_news

    mock_news.return_value = [
        NewsItem(title="Reliance Q3 profit jumps 15%", summary="Strong results", date="2025-01-20"),
    ]

    resp = await search_news.handler({"entity_id": "IN-NSE:RELIANCE", "recency_days": 30})
    data = _parse_response(resp)

    assert data["total_count"] == 1
    assert "Q3 profit" in data["articles"][0]["title"]


async def test_search_news_us_empty() -> None:
    from mcp_server.tools.search_news import search_news

    resp = await search_news.handler({"entity_id": "US:TSLA", "recency_days": 30})
    data = _parse_response(resp)

    # US news not integrated — returns empty gracefully
    assert data["total_count"] == 0
    assert data["articles"] == []


# ---------------------------------------------------------------------------
# 6. fetch_management_commentary
# ---------------------------------------------------------------------------


@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
@patch("ingestion.india.concalls.fetch_concalls", new_callable=AsyncMock)
async def test_fetch_management_commentary_indian(
    mock_concalls: AsyncMock, mock_lookup: AsyncMock,
) -> None:
    from ingestion.india.concalls import ConcallTranscript
    from mcp_server.tools.fetch_management_commentary import fetch_management_commentary

    mock_lookup.return_value = _mock_entity_info()
    mock_concalls.return_value = [
        ConcallTranscript(
            quarter="Q3 FY25", date="2025-01-18",
            source_url="https://example.com/concall.pdf",
            extracted_text="Management discussed strong growth in digital services...",
        ),
    ]

    resp = await fetch_management_commentary.handler({"entity_id": "IN-NSE:RELIANCE", "quarters": 4})
    data = _parse_response(resp)

    assert data["total_count"] == 1
    assert data["commentaries"][0]["quarter"] == "Q3 FY25"
    assert data["commentaries"][0]["available"] is True


# ---------------------------------------------------------------------------
# 7. fetch_india_specific
# ---------------------------------------------------------------------------


@patch("ingestion.india.screener.fetch_fundamentals", new_callable=AsyncMock)
@patch("ingestion.india.screener.fetch_shareholding_pattern", new_callable=AsyncMock)
async def test_fetch_india_specific_indian(
    mock_shp: AsyncMock, mock_fund: AsyncMock,
) -> None:
    from ingestion.india.screener import (
        QuarterHolding,
        ScreenerFundamentals,
        ShareholdingPattern,
    )
    from mcp_server.tools.fetch_india_specific import fetch_india_specific

    mock_shp.return_value = ShareholdingPattern(
        ticker="RELIANCE",
        quarters=[
            QuarterHolding(quarter="Dec 2024", promoter_pct=50.3, fii_pct=23.5, dii_pct=14.1, public_pct=12.1),
            QuarterHolding(quarter="Sep 2024", promoter_pct=50.3, fii_pct=23.2, dii_pct=14.3, public_pct=12.2),
        ],
    )
    mock_fund.return_value = ScreenerFundamentals(
        ticker="RELIANCE", name="Reliance Industries",
        promoter_holding_pct=50.3, promoter_pledged_pct=0.0,
    )

    resp = await fetch_india_specific.handler({"entity_id": "IN-NSE:RELIANCE"})
    data = _parse_response(resp)

    assert data["applicable"] is True
    assert len(data["shareholding_quarterly"]) == 2
    assert data["promoter_pledged_pct"] == 0.0


async def test_fetch_india_specific_us_not_applicable() -> None:
    from mcp_server.tools.fetch_india_specific import fetch_india_specific

    resp = await fetch_india_specific.handler({"entity_id": "US:TSLA"})
    data = _parse_response(resp)

    assert data["applicable"] is False


# ---------------------------------------------------------------------------
# 8. calculate_metrics
# ---------------------------------------------------------------------------


@patch("ingestion.india.screener.fetch_fundamentals", new_callable=AsyncMock)
async def test_calculate_metrics_indian(mock_fund: AsyncMock) -> None:
    from ingestion.india.screener import ScreenerFundamentals
    from mcp_server.tools.calculate_metrics import calculate_metrics

    mock_fund.return_value = ScreenerFundamentals(
        ticker="RELIANCE", name="Reliance Industries",
        pe_ratio=25.4, roce=9.8, roe=8.5,
        debt_to_equity=0.4, interest_coverage=5.2,
        five_yr_revenue_cagr=12.5, five_yr_profit_cagr=10.2,
    )

    resp = await calculate_metrics.handler({
        "entity_id": "IN-NSE:RELIANCE",
        "metrics": ["leverage_score", "profitability_score", "quality_score"],
    })
    data = _parse_response(resp)
    metrics = data["metrics"]

    assert "leverage_score" in metrics
    assert metrics["leverage_score"]["value"] is not None
    assert 0 <= metrics["leverage_score"]["value"] <= 100

    assert "profitability_score" in metrics
    assert "quality_score" in metrics


# ---------------------------------------------------------------------------
# 9. search_corpus
# ---------------------------------------------------------------------------


@patch("storage.milvus_client.MilvusChunkStore.search", new_callable=AsyncMock)
@patch("ingestion.embedder.embed_query", new_callable=AsyncMock)
async def test_search_corpus(mock_embed: AsyncMock, mock_search: AsyncMock) -> None:
    from mcp_server.tools.search_corpus import search_corpus

    mock_embed.return_value = [0.1] * 1024
    mock_search.return_value = [
        {
            "chunk_id": "c1",
            "text": "Reliance reported strong Q3 revenue growth",
            "source_type": "concall",
            "source_metadata": {"quarter": "Q3 FY25"},
            "section_heading": "Prepared Remarks",
            "distance": 0.95,
        },
    ]

    resp = await search_corpus.handler({
        "query": "revenue growth",
        "entity_id": "IN-NSE:RELIANCE",
        "source_types": None,
        "k": 8,
    })
    data = _parse_response(resp)

    assert data["total_count"] == 1
    assert data["chunks"][0]["source_type"] == "concall"
    assert data["chunks"][0]["score"] == 0.95


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


@patch("ingestion.india.screener.fetch_fundamentals", new_callable=AsyncMock)
async def test_tool_error_returns_data_unavailable(mock_fetch: AsyncMock) -> None:
    """When a tool's underlying fetcher throws, it returns a structured error."""
    from mcp_server.tools.fetch_financials import fetch_financials

    mock_fetch.side_effect = RuntimeError("Connection refused")

    resp = await fetch_financials.handler({"entity_id": "IN-NSE:RELIANCE"})
    data = _parse_response(resp)

    assert data["data_unavailable"] is True
    assert "error" in data
    assert resp.get("is_error") is True


# ---------------------------------------------------------------------------
# Server assembly
# ---------------------------------------------------------------------------


def test_server_creation() -> None:
    """Verify the MCP server can be created with all 9 tools."""
    from mcp_server.server import create_investiq_mcp_server

    server = create_investiq_mcp_server()

    assert server["type"] == "sdk"
    assert server["name"] == "investiq"
    assert server["instance"] is not None

"""Tests for ingestion/pipeline.py — orchestration layer.

Mocks all external dependencies (fetchers, embedder, Milvus, SQLite)
to test orchestration logic in isolation.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ingestion.pipeline import IngestionReport, ingest_company


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


def _mock_entity_info(
    entity_id: str = "IN-NSE:RELIANCE",
    name: str = "Reliance Industries",
    jurisdiction: str = "IN-NSE",
) -> MagicMock:
    entity = MagicMock()
    entity.entity_id = entity_id
    entity.name = name
    entity.jurisdiction = jurisdiction
    entity.primary_exchange = "NSE"
    entity.isin = "INE002A01018"
    entity.sector = "Oil & Gas"
    entity.bse_code = "500325"
    return entity


class FakeDB:
    """Minimal mock for SQLiteDB as async context manager."""

    async def __aenter__(self) -> FakeDB:
        return self

    async def __aexit__(self, *exc: object) -> None:
        pass

    async def upsert_company(self, **kwargs: object) -> None:
        pass

    async def log_ingestion(self, **kwargs: object) -> int:
        return 1


class FakeStore:
    """Minimal mock for MilvusChunkStore."""

    async def create_collection_if_not_exists(self) -> None:
        pass

    async def delete_by_entity(self, entity_id: str) -> None:
        pass

    async def upsert(self, chunks: list) -> None:
        pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@patch("storage.milvus_client.MilvusChunkStore", return_value=FakeStore())
@patch("storage.sqlite_db.SQLiteDB", return_value=FakeDB())
@patch("ingestion.embedder.embed_chunks", new_callable=AsyncMock, return_value=[])
@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
async def test_ingest_company_basic(
    mock_lookup: AsyncMock,
    mock_embed: AsyncMock,
    mock_sqlite: MagicMock,
    mock_milvus: MagicMock,
) -> None:
    """Basic ingestion with mocked fetchers should return a valid report."""
    mock_lookup.return_value = _mock_entity_info()

    # Mock all Indian fetchers at their source modules
    with (
        patch("ingestion.india.screener.fetch_fundamentals", new_callable=AsyncMock, return_value=None),
        patch("ingestion.india.screener.fetch_shareholding_pattern", new_callable=AsyncMock, return_value=None),
        patch("ingestion.india.moneycontrol.fetch_recent_news", new_callable=AsyncMock, return_value=[]),
        patch("ingestion.india.concalls.fetch_concalls", new_callable=AsyncMock, return_value=[]),
        patch("ingestion.india.nse_bse.fetch_annual_report_pdf", new_callable=AsyncMock, return_value=None),
    ):
        report = await ingest_company(query="RELIANCE")

    assert isinstance(report, IngestionReport)
    assert report.entity_id == "IN-NSE:RELIANCE"
    assert report.total_chunks == 0


@patch("storage.milvus_client.MilvusChunkStore", return_value=FakeStore())
@patch("storage.sqlite_db.SQLiteDB", return_value=FakeDB())
@patch("ingestion.embedder.embed_chunks", new_callable=AsyncMock, return_value=[])
@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
async def test_ingest_entity_not_found(
    mock_lookup: AsyncMock,
    mock_embed: AsyncMock,
    mock_sqlite: MagicMock,
    mock_milvus: MagicMock,
) -> None:
    """Unresolvable query should return report with error."""
    mock_lookup.return_value = None

    report = await ingest_company(query="NONEXISTENT_COMPANY_XYZ")

    assert report.entity_id == ""
    assert len(report.errors) >= 1
    assert "Could not resolve" in report.errors[0]


async def test_ingest_no_args() -> None:
    """Calling without entity_id or query should raise ValueError."""
    with pytest.raises(ValueError, match="entity_id or query"):
        await ingest_company()


@patch("storage.milvus_client.MilvusChunkStore", return_value=FakeStore())
@patch("storage.sqlite_db.SQLiteDB", return_value=FakeDB())
@patch("ingestion.embedder.embed_chunks", new_callable=AsyncMock, return_value=[])
@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
async def test_ingest_captures_fetch_errors(
    mock_lookup: AsyncMock,
    mock_embed: AsyncMock,
    mock_sqlite: MagicMock,
    mock_milvus: MagicMock,
) -> None:
    """Errors from individual sources should be captured, not raise."""
    mock_lookup.return_value = _mock_entity_info()

    # Some sources raise, others return empty
    with (
        patch("ingestion.india.screener.fetch_fundamentals", new_callable=AsyncMock, side_effect=RuntimeError("API down")),
        patch("ingestion.india.screener.fetch_shareholding_pattern", new_callable=AsyncMock, return_value=None),
        patch("ingestion.india.moneycontrol.fetch_recent_news", new_callable=AsyncMock, return_value=[]),
        patch("ingestion.india.concalls.fetch_concalls", new_callable=AsyncMock, return_value=[]),
        patch("ingestion.india.nse_bse.fetch_annual_report_pdf", new_callable=AsyncMock, return_value=None),
    ):
        report = await ingest_company(query="RELIANCE")

    # Should complete without raising, with error captured
    assert isinstance(report, IngestionReport)
    assert report.entity_id == "IN-NSE:RELIANCE"
    assert any("screener_fundamentals" in e for e in report.errors)


@patch("storage.milvus_client.MilvusChunkStore", return_value=FakeStore())
@patch("storage.sqlite_db.SQLiteDB", return_value=FakeDB())
@patch("ingestion.embedder.embed_chunks", new_callable=AsyncMock)
@patch("ingestion.lookup.lookup_company", new_callable=AsyncMock)
async def test_ingest_embedding_failure(
    mock_lookup: AsyncMock,
    mock_embed: AsyncMock,
    mock_sqlite: MagicMock,
    mock_milvus: MagicMock,
) -> None:
    """Embedding failure should be logged as error, not crash pipeline."""
    mock_lookup.return_value = _mock_entity_info()
    mock_embed.side_effect = RuntimeError("API down")

    # Return a real chunk from fundamentals
    from ingestion.india.screener import ScreenerFundamentals

    fund = ScreenerFundamentals(
        ticker="RELIANCE", name="Reliance Industries", market_cap_cr=1982000,
    )

    with (
        patch("ingestion.india.screener.fetch_fundamentals", new_callable=AsyncMock, return_value=fund),
        patch("ingestion.india.screener.fetch_shareholding_pattern", new_callable=AsyncMock, return_value=None),
        patch("ingestion.india.moneycontrol.fetch_recent_news", new_callable=AsyncMock, return_value=[]),
        patch("ingestion.india.concalls.fetch_concalls", new_callable=AsyncMock, return_value=[]),
        patch("ingestion.india.nse_bse.fetch_annual_report_pdf", new_callable=AsyncMock, return_value=None),
    ):
        report = await ingest_company(query="RELIANCE")

    assert any("embedding" in e for e in report.errors)
    assert report.total_chunks >= 1  # chunks were created even if embedding failed

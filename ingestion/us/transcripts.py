"""HuggingFace earnings transcript dataset — US earnings call transcripts.

Uses the Hugging Face datasets library to load earnings call transcripts
from publicly available datasets. Falls back gracefully when a ticker is
not found in the dataset.

The dataset is cached locally on first download via HuggingFace's cache.

Usage note: This module is for personal portfolio research only. Transcript
data comes from publicly available HuggingFace datasets.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Dataset identifier on Hugging Face
HF_DATASET = "jlh-ibm/earnings_call"

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class Transcript(BaseModel, frozen=True):
    """An earnings call transcript for a single quarter."""

    ticker: str
    quarter: str  # e.g. "Q3 2024"
    date: str = ""
    full_text: str = ""
    source: str = "HF earnings_call"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ticker_from_entity_id(entity_id: str) -> str:
    """Extract the bare ticker from an entity_id like 'US:AAPL'."""
    if ":" in entity_id:
        return entity_id.split(":", 1)[1]
    return entity_id


def _load_dataset_sync(ticker: str, num_quarters: int) -> list[dict[str, Any]]:
    """Synchronous dataset loading — designed to run in a thread.

    Loads the HuggingFace earnings_call dataset and filters for the given ticker.
    The dataset is cached locally by HuggingFace after first download.
    """
    try:
        from datasets import load_dataset

        ds = load_dataset(HF_DATASET, split="train", trust_remote_code=True)

        # Filter for the ticker — column names vary by dataset
        results: list[dict[str, Any]] = []
        ticker_upper = ticker.upper()

        for row in ds:
            row_dict = dict(row) if not isinstance(row, dict) else row

            # Try common column name patterns for ticker
            row_ticker = str(
                row_dict.get("ticker", "")
                or row_dict.get("symbol", "")
                or row_dict.get("company_ticker", "")
            ).upper()

            if row_ticker != ticker_upper:
                continue

            results.append(row_dict)
            if len(results) >= num_quarters:
                break

        return results

    except ImportError:
        logger.warning("datasets library not installed, cannot fetch transcripts")
        return []
    except Exception as exc:
        logger.warning("Error loading HF dataset for %s: %s", ticker, exc)
        return []


def _row_to_transcript(ticker: str, row: dict[str, Any]) -> Transcript:
    """Convert a dataset row dict to a Transcript model."""
    # Extract text — try common column names
    text = str(
        row.get("transcript", "")
        or row.get("text", "")
        or row.get("full_text", "")
        or row.get("content", "")
    )

    # Extract quarter/date info
    quarter = str(
        row.get("quarter", "")
        or row.get("fiscal_quarter", "")
        or row.get("period", "")
    )
    date = str(
        row.get("date", "")
        or row.get("call_date", "")
        or row.get("earnings_date", "")
    )

    # If quarter is empty, try to construct from date
    if not quarter and date:
        quarter = date

    return Transcript(
        ticker=ticker,
        quarter=quarter,
        date=date,
        full_text=text,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_transcripts(
    entity_id: str,
    num_quarters: int = 4,
) -> list[Transcript]:
    """Fetch earnings call transcripts for a US company from HuggingFace.

    Uses the jlh-ibm/earnings_call dataset. The dataset is downloaded and
    cached locally on first access.

    Args:
        entity_id: Canonical entity identifier (e.g. "US:AAPL").
        num_quarters: Number of recent quarters to return (default 4).

    Returns:
        List of Transcript models. Returns [] gracefully if the ticker
        is not found in the dataset or the dataset can't be loaded.

    Note:
        For personal/portfolio research use only. Dataset sourced from
        public HuggingFace repository.
    """
    ticker = _ticker_from_entity_id(entity_id)

    rows = await asyncio.to_thread(_load_dataset_sync, ticker, num_quarters)

    if not rows:
        logger.info("No transcripts found for %s in HF dataset", ticker)
        return []

    transcripts = [_row_to_transcript(ticker, row) for row in rows]
    return transcripts

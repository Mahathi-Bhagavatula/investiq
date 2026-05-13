"""Tests for ingestion/india/moneycontrol.py — MoneyControl news scraper."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest
import respx

if TYPE_CHECKING:
    from pathlib import Path

from ingestion.cache import CachedHTTPClient
from ingestion.india.moneycontrol import (
    NewsItem,
    _extract_article_body,
    _extract_news_items,
    _name_to_slug,
    _parse_article_date,
    _ticker_from_entity_id,
    fetch_news_article,
    fetch_recent_news,
)

# ---------------------------------------------------------------------------
# Sample HTML fixtures
# ---------------------------------------------------------------------------

SAMPLE_NEWS_PAGE = """
<html>
<body>
<div class="content_wrapper">
  <ul>
    <li class="clearfix">
      <h2><a href="https://www.moneycontrol.com/news/business/reliance-q3.html">
        Reliance Q3 results beat estimates
      </a></h2>
      <p>Reliance Industries reported Q3 revenue above analyst consensus.</p>
      <span class="date_text date">January 15, 2025 10:30 AM IST</span>
    </li>
    <li class="clearfix">
      <h2><a href="/news/business/reliance-agm.html">
        Reliance AGM 2025: Key takeaways
      </a></h2>
      <p>Mukesh Ambani outlined plans for green energy expansion.</p>
      <span class="date_text date">Aug 15, 2024</span>
    </li>
    <li class="clearfix">
      <h2><a href="https://www.moneycontrol.com/news/markets/reliance-retail.html">
        Reliance Retail expansion plans
      </a></h2>
      <p>Reliance Retail plans to open 500 new stores.</p>
      <span class="date_text date">2024-12-01</span>
    </li>
  </ul>
</div>
</body>
</html>
"""

SAMPLE_ARTICLE_PAGE = """
<html>
<body>
<div class="article_content">
  <p>Reliance Industries reported a strong quarter.</p>
  <p>Revenue grew 15% year-over-year, beating consensus estimates.</p>
  <p>The Jio Platforms business continued to show momentum.</p>
</div>
</body>
</html>
"""

SAMPLE_NEWS_PAGE_CARDS = """
<html>
<body>
<article class="news-card">
  <h3><a href="https://www.moneycontrol.com/news/tcs-deal.html">TCS wins mega deal</a></h3>
  <p>TCS has won a $500 million outsourcing contract.</p>
  <span class="time_label time">Jan 10, 2025</span>
</article>
<article class="news-card">
  <h3><a href="https://www.moneycontrol.com/news/tcs-results.html">TCS Q3 results</a></h3>
  <p>TCS delivered better than expected margins.</p>
  <span class="datetime time">Dec 20, 2024</span>
</article>
</body>
</html>
"""

EMPTY_HTML = "<html><body><h1>Not Found</h1></body></html>"


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------


class TestTickerFromEntityId:
    def test_full_entity_id(self) -> None:
        assert _ticker_from_entity_id("IN-NSE:RELIANCE") == "RELIANCE"

    def test_bare_ticker(self) -> None:
        assert _ticker_from_entity_id("RELIANCE") == "RELIANCE"


class TestNameToSlug:
    def test_basic_company(self) -> None:
        assert _name_to_slug("Reliance Industries Limited") == "reliance-industries"

    def test_ltd_suffix(self) -> None:
        assert _name_to_slug("TCS Ltd") == "tcs"

    def test_inc_suffix(self) -> None:
        assert _name_to_slug("Apple Inc.") == "apple"

    def test_already_slug(self) -> None:
        assert _name_to_slug("reliance") == "reliance"

    def test_special_characters(self) -> None:
        slug = _name_to_slug("Bajaj Finance & Holdings")
        assert slug == "bajaj-finance-holdings"


class TestParseArticleDate:
    def test_full_datetime_ist(self) -> None:
        assert _parse_article_date("January 15, 2025 10:30 AM IST") == "2025-01-15"

    def test_short_month(self) -> None:
        assert _parse_article_date("Aug 15, 2024") == "2024-08-15"

    def test_iso_format(self) -> None:
        assert _parse_article_date("2024-12-01") == "2024-12-01"

    def test_day_month_year(self) -> None:
        assert _parse_article_date("15 Jan 2025") == "2025-01-15"

    def test_fallback_pattern(self) -> None:
        assert _parse_article_date("Some text 2025-01-15 more text") == "2025-01-15"

    def test_unparseable(self) -> None:
        assert _parse_article_date("unknown") == "unknown"


# ---------------------------------------------------------------------------
# Unit tests: HTML parsing
# ---------------------------------------------------------------------------


class TestExtractNewsItems:
    def test_clearfix_list_items(self) -> None:
        """Should parse news items from clearfix list structure."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(SAMPLE_NEWS_PAGE, "lxml")
        items = _extract_news_items(soup)
        assert len(items) == 3
        assert "Reliance Q3" in items[0].title
        assert items[0].url.startswith("https://")
        assert items[0].source == "MoneyControl"

    def test_article_card_structure(self) -> None:
        """Should parse news items from article card structure."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(SAMPLE_NEWS_PAGE_CARDS, "lxml")
        items = _extract_news_items(soup)
        assert len(items) == 2
        assert "TCS wins mega deal" in items[0].title

    def test_empty_page(self) -> None:
        """Should return empty list for page with no news."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(EMPTY_HTML, "lxml")
        items = _extract_news_items(soup)
        assert items == []

    def test_relative_urls_made_absolute(self) -> None:
        """Relative URLs should be prefixed with MC_BASE."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(SAMPLE_NEWS_PAGE, "lxml")
        items = _extract_news_items(soup)
        # Second item has relative URL
        assert items[1].url.startswith("https://www.moneycontrol.com")


class TestExtractArticleBody:
    def test_article_content_div(self) -> None:
        """Should extract text from article_content div."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(SAMPLE_ARTICLE_PAGE, "lxml")
        body = _extract_article_body(soup)
        assert "strong quarter" in body
        assert "Revenue grew" in body
        assert "Jio Platforms" in body

    def test_empty_page(self) -> None:
        """Should return empty string for page with no article body."""
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(EMPTY_HTML, "lxml")
        body = _extract_article_body(soup)
        assert body == ""


# ---------------------------------------------------------------------------
# Integration tests: fetch_recent_news
# ---------------------------------------------------------------------------


class TestFetchRecentNews:
    @respx.mock
    async def test_fetches_news(self, tmp_path: Path) -> None:
        """Should parse news items from MoneyControl tag page."""
        respx.get("https://www.moneycontrol.com/news/tags/reliance.html").mock(
            return_value=httpx.Response(200, text=SAMPLE_NEWS_PAGE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.moneycontrol.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            items = await fetch_recent_news("IN-NSE:RELIANCE")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(items) == 3
        assert all(isinstance(i, NewsItem) for i in items)
        assert "Reliance Q3" in items[0].title

    @respx.mock
    async def test_404_returns_empty(self, tmp_path: Path) -> None:
        """Should return empty list on 404."""
        respx.get("https://www.moneycontrol.com/news/tags/fakeco.html").mock(
            return_value=httpx.Response(404, text="Not Found")
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.moneycontrol.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            items = await fetch_recent_news("IN-NSE:FAKECO")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert items == []

    @respx.mock
    async def test_connection_error_returns_empty(self, tmp_path: Path) -> None:
        """Should return empty list on connection error."""
        respx.get("https://www.moneycontrol.com/news/tags/reliance.html").mock(
            side_effect=httpx.ConnectError("timeout")
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.moneycontrol.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            items = await fetch_recent_news("IN-NSE:RELIANCE")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert items == []


# ---------------------------------------------------------------------------
# Integration tests: fetch_news_article
# ---------------------------------------------------------------------------


class TestFetchNewsArticle:
    @respx.mock
    async def test_fetches_article(self, tmp_path: Path) -> None:
        """Should extract article body text."""
        url = "https://www.moneycontrol.com/news/business/reliance-q3.html"
        respx.get(url).mock(
            return_value=httpx.Response(200, text=SAMPLE_ARTICLE_PAGE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.moneycontrol.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            body = await fetch_news_article(url)
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert "strong quarter" in body

    async def test_empty_url_returns_empty(self) -> None:
        """Should return empty string for empty URL."""
        body = await fetch_news_article("")
        assert body == ""


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_news_item_frozen(self) -> None:
        item = NewsItem(title="Test", source="MoneyControl")
        with pytest.raises(Exception):
            item.title = "Modified"  # type: ignore[misc]

    def test_news_item_defaults(self) -> None:
        item = NewsItem(title="Test")
        assert item.summary == ""
        assert item.date == ""
        assert item.url == ""
        assert item.source == "MoneyControl"

    def test_news_item_serialization(self) -> None:
        item = NewsItem(
            title="Test article",
            summary="Summary here",
            date="2025-01-15",
            url="https://example.com",
        )
        restored = NewsItem.model_validate(item.model_dump())
        assert restored == item

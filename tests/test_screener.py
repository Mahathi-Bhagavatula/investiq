"""Tests for ingestion/india/screener.py — screener.in scraper."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest
import respx

if TYPE_CHECKING:
    from pathlib import Path

from ingestion.cache import CachedHTTPClient
from ingestion.india.screener import (
    PeerEntry,
    QuarterHolding,
    ScreenerFundamentals,
    ShareholdingPattern,
    YearValue,
    _parse_number,
    _ticker_from_entity_id,
    fetch_fundamentals,
    fetch_peers,
    fetch_shareholding_pattern,
)

# ---------------------------------------------------------------------------
# Sample HTML fixtures
# ---------------------------------------------------------------------------

SAMPLE_SCREENER_HTML = """
<html>
<head><title>Reliance Industries - Financial Statements</title></head>
<body>
<h1>Reliance Industries Limited</h1>

<div id="top-ratios">
  <ul>
    <li>
      <span class="name">Market Cap ₹</span>
      <span class="number">17,82,348</span>
    </li>
    <li>
      <span class="name">Current Price ₹</span>
      <span class="number">1,315</span>
    </li>
    <li>
      <span class="name">Stock P/E</span>
      <span class="number">26.8</span>
    </li>
    <li>
      <span class="name">Book Value ₹</span>
      <span class="number">1,186</span>
    </li>
    <li>
      <span class="name">Dividend Yield %</span>
      <span class="number">0.38</span>
    </li>
    <li>
      <span class="name">ROCE %</span>
      <span class="number">11.2</span>
    </li>
    <li>
      <span class="name">ROE %</span>
      <span class="number">8.94</span>
    </li>
    <li>
      <span class="name">Debt to Equity</span>
      <span class="number">0.42</span>
    </li>
    <li>
      <span class="name">Interest Coverage</span>
      <span class="number">4.85</span>
    </li>
    <li>
      <span class="name">Promoter Holding %</span>
      <span class="number">50.3</span>
    </li>
  </ul>
</div>

<section id="profit-loss">
  <h2>Profit & Loss</h2>
  <table>
    <thead>
      <tr><th></th><th>Mar 2020</th><th>Mar 2021</th><th>Mar 2022</th><th>Mar 2023</th><th>Mar 2024</th></tr>
    </thead>
    <tbody>
      <tr><td class="text">Sales</td><td>6,11,645</td><td>5,39,238</td><td>7,92,756</td><td>9,01,064</td><td>9,66,382</td></tr>
      <tr><td class="text">Expenses</td><td>5,09,024</td><td>4,18,614</td><td>6,35,234</td><td>7,36,594</td><td>7,88,370</td></tr>
      <tr><td class="text">Net Profit</td><td>39,354</td><td>49,128</td><td>60,702</td><td>73,670</td><td>69,621</td></tr>
      <tr><td class="text">EPS</td><td>58.1</td><td>72.5</td><td>89.7</td><td>108.9</td><td>102.9</td></tr>
    </tbody>
  </table>
</section>

<section id="peer-comparison">
  <h2>Peer Comparison</h2>
  <table>
    <thead>
      <tr><th>Name</th><th>Market Cap</th><th>P/E</th><th>ROCE %</th><th>Sales Growth 5yr %</th></tr>
    </thead>
    <tbody>
      <tr><td>Reliance Industries</td><td>17,82,348</td><td>26.8</td><td>11.2</td><td>12.5</td></tr>
      <tr><td>Adani Enterprises</td><td>3,40,000</td><td>75.4</td><td>14.8</td><td>42.3</td></tr>
      <tr><td>Tata Power</td><td>1,10,000</td><td>32.1</td><td>9.2</td><td>8.7</td></tr>
    </tbody>
  </table>
</section>

<section id="shareholding">
  <h2>Shareholding Pattern</h2>
  <table>
    <thead>
      <tr><th></th><th>Dec 2024</th><th>Sep 2024</th><th>Jun 2024</th><th>Mar 2024</th></tr>
    </thead>
    <tbody>
      <tr><td>Promoters</td><td>50.30</td><td>50.30</td><td>50.33</td><td>50.33</td></tr>
      <tr><td>FIIs</td><td>22.14</td><td>22.59</td><td>22.71</td><td>23.15</td></tr>
      <tr><td>DIIs</td><td>15.72</td><td>15.42</td><td>15.11</td><td>14.87</td></tr>
      <tr><td>Public</td><td>11.84</td><td>11.69</td><td>11.85</td><td>11.65</td></tr>
    </tbody>
  </table>
</section>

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

    def test_ns_suffix_stripped(self) -> None:
        assert _ticker_from_entity_id("RELIANCE.NS") == "RELIANCE"

    def test_bo_suffix_stripped(self) -> None:
        assert _ticker_from_entity_id("IN-BSE:RELIANCE.BO") == "RELIANCE"


class TestParseNumber:
    def test_plain_number(self) -> None:
        assert _parse_number("123.45") == 123.45

    def test_comma_separated(self) -> None:
        assert _parse_number("17,82,348") == 1782348.0

    def test_percentage(self) -> None:
        assert _parse_number("11.2%") == 11.2

    def test_rupee_symbol(self) -> None:
        assert _parse_number("₹ 1,315") == 1315.0

    def test_dash(self) -> None:
        assert _parse_number("--") is None

    def test_empty(self) -> None:
        assert _parse_number("") is None

    def test_none(self) -> None:
        assert _parse_number(None) is None


# ---------------------------------------------------------------------------
# Integration tests: fetch_fundamentals
# ---------------------------------------------------------------------------


class TestFetchFundamentals:
    @respx.mock
    async def test_parses_fundamentals(self, tmp_path: Path) -> None:
        """Should parse key financial metrics from the screener page."""
        url = "https://www.screener.in/company/RELIANCE/"
        respx.get(url).mock(return_value=httpx.Response(200, text=SAMPLE_SCREENER_HTML))

        # Patch cache dir to tmp
        import ingestion.india.screener as mod

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.screener.in"] = None

        mod_client = CachedHTTPClient
        mod_client.__init__ = patched_init  # type: ignore[assignment]

        try:
            data = await fetch_fundamentals("IN-NSE:RELIANCE")
        finally:
            mod_client.__init__ = original_init  # type: ignore[assignment]

        assert data.ticker == "RELIANCE"
        assert data.name == "Reliance Industries Limited"
        assert data.market_cap_cr == 1782348.0
        assert data.current_price == 1315.0
        assert data.pe_ratio == 26.8
        assert data.roce == 11.2
        assert data.debt_to_equity == 0.42
        assert data.last_updated != ""

    @respx.mock
    async def test_handles_failed_fetch(self, tmp_path: Path) -> None:
        """Failed fetch should return a minimal ScreenerFundamentals."""
        url = "https://www.screener.in/company/FAKECO/"
        respx.get(url).mock(side_effect=httpx.ConnectError("timeout"))

        import ingestion.india.screener as mod

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.screener.in"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            data = await fetch_fundamentals("IN-NSE:FAKECO")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert data.ticker == "FAKECO"
        assert data.market_cap_cr is None

    @respx.mock
    async def test_parses_financial_tables(self, tmp_path: Path) -> None:
        """Should extract 5-year sales, profit, and EPS data."""
        url = "https://www.screener.in/company/RELIANCE/"
        respx.get(url).mock(return_value=httpx.Response(200, text=SAMPLE_SCREENER_HTML))

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.screener.in"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            data = await fetch_fundamentals("IN-NSE:RELIANCE")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(data.sales_5yr) == 5
        assert data.sales_5yr[0].year == "Mar 2020"
        assert data.sales_5yr[0].value == 611645.0

        assert len(data.profit_5yr) == 5
        assert data.eps_5yr[-1].value == 102.9


# ---------------------------------------------------------------------------
# Integration tests: fetch_peers
# ---------------------------------------------------------------------------


class TestFetchPeers:
    @respx.mock
    async def test_parses_peers(self, tmp_path: Path) -> None:
        """Should extract peer comparison table."""
        url = "https://www.screener.in/company/RELIANCE/"
        respx.get(url).mock(return_value=httpx.Response(200, text=SAMPLE_SCREENER_HTML))

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.screener.in"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            peers = await fetch_peers("IN-NSE:RELIANCE")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(peers) == 3
        assert peers[0].name == "Reliance Industries"
        assert peers[0].market_cap == 1782348.0
        assert peers[0].pe == 26.8
        assert peers[1].name == "Adani Enterprises"
        assert peers[1].roce == 14.8

    @respx.mock
    async def test_empty_page(self, tmp_path: Path) -> None:
        """Should return empty list when page has no peer data."""
        url = "https://www.screener.in/company/FAKECO/"
        respx.get(url).mock(return_value=httpx.Response(200, text=EMPTY_HTML))

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.screener.in"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            peers = await fetch_peers("IN-NSE:FAKECO")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert peers == []


# ---------------------------------------------------------------------------
# Integration tests: fetch_shareholding_pattern
# ---------------------------------------------------------------------------


class TestFetchShareholdingPattern:
    @respx.mock
    async def test_parses_shareholding(self, tmp_path: Path) -> None:
        """Should extract quarterly shareholding percentages."""
        url = "https://www.screener.in/company/RELIANCE/"
        respx.get(url).mock(return_value=httpx.Response(200, text=SAMPLE_SCREENER_HTML))

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.screener.in"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            sh = await fetch_shareholding_pattern("IN-NSE:RELIANCE")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert sh.ticker == "RELIANCE"
        assert len(sh.quarters) == 4
        assert sh.quarters[0].quarter == "Dec 2024"
        assert sh.quarters[0].promoter_pct == 50.30
        assert sh.quarters[0].fii_pct == 22.14
        assert sh.quarters[0].dii_pct == 15.72
        assert sh.quarters[0].public_pct == 11.84

    @respx.mock
    async def test_handles_missing_section(self, tmp_path: Path) -> None:
        """Should return empty quarters when section is missing."""
        url = "https://www.screener.in/company/FAKECO/"
        respx.get(url).mock(return_value=httpx.Response(200, text=EMPTY_HTML))

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.screener.in"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            sh = await fetch_shareholding_pattern("IN-NSE:FAKECO")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert sh.ticker == "FAKECO"
        assert sh.quarters == []


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_screener_fundamentals_frozen(self) -> None:
        data = ScreenerFundamentals(ticker="TCS", name="TCS Ltd")
        with pytest.raises(Exception):
            data.ticker = "INFY"  # type: ignore[misc]

    def test_peer_entry_serialization(self) -> None:
        peer = PeerEntry(ticker="TCS", name="TCS Ltd", market_cap=1200000, pe=32.5)
        restored = PeerEntry.model_validate(peer.model_dump())
        assert restored == peer

    def test_year_value(self) -> None:
        yv = YearValue(year="Mar 2024", value=966382.0)
        assert yv.year == "Mar 2024"
        assert yv.value == 966382.0

    def test_quarter_holding(self) -> None:
        qh = QuarterHolding(quarter="Dec 2024", promoter_pct=50.3, fii_pct=22.1)
        assert qh.dii_pct is None
        assert qh.public_pct is None

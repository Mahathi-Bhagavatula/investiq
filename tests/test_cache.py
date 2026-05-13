"""Tests for ingestion/cache.py — disk-cached HTTP client."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
import pytest
import respx

if TYPE_CHECKING:
    from pathlib import Path

from ingestion.cache import (
    CachedHTTPClient,
    CachedResponse,
    CacheEntry,
    _compute_cache_key,
    _get_ttl_for_url,
    _read_cache,
    _write_cache,
    clear_cache,
    get_cache_stats,
)

# ---------------------------------------------------------------------------
# Cache key computation
# ---------------------------------------------------------------------------


class TestComputeCacheKey:
    def test_deterministic(self) -> None:
        key1 = _compute_cache_key("GET", "https://example.com/data")
        key2 = _compute_cache_key("GET", "https://example.com/data")
        assert key1 == key2

    def test_method_sensitive(self) -> None:
        get_key = _compute_cache_key("GET", "https://example.com/data")
        post_key = _compute_cache_key("POST", "https://example.com/data")
        assert get_key != post_key

    def test_method_case_insensitive(self) -> None:
        key1 = _compute_cache_key("get", "https://example.com/data")
        key2 = _compute_cache_key("GET", "https://example.com/data")
        assert key1 == key2

    def test_param_order_independent(self) -> None:
        key1 = _compute_cache_key("GET", "https://example.com", params={"a": "1", "b": "2"})
        key2 = _compute_cache_key("GET", "https://example.com", params={"b": "2", "a": "1"})
        assert key1 == key2

    def test_different_urls_different_keys(self) -> None:
        key1 = _compute_cache_key("GET", "https://example.com/a")
        key2 = _compute_cache_key("GET", "https://example.com/b")
        assert key1 != key2


# ---------------------------------------------------------------------------
# TTL lookup
# ---------------------------------------------------------------------------


class TestGetTtlForUrl:
    def test_screener_in(self) -> None:
        assert _get_ttl_for_url("https://www.screener.in/api/company/RELIANCE/") == 86400

    def test_nseindia(self) -> None:
        assert _get_ttl_for_url("https://www.nseindia.com/get-quotes/equity?symbol=TCS") == 21600

    def test_yahoo(self) -> None:
        assert _get_ttl_for_url("https://finance.yahoo.com/quote/AAPL") == 3600

    def test_sec_gov(self) -> None:
        assert _get_ttl_for_url("https://www.sec.gov/cgi-bin/browse-edgar") == 2592000

    def test_default(self) -> None:
        assert _get_ttl_for_url("https://unknown-site.com/data") == 3600


# ---------------------------------------------------------------------------
# Cache read/write
# ---------------------------------------------------------------------------


class TestCacheReadWrite:
    def test_write_and_read(self, tmp_path: Path) -> None:
        entry = CacheEntry(
            url="https://example.com/test",
            method="GET",
            fetched_at=datetime.now(UTC).isoformat(),
            status_code=200,
            response_text='{"ok": true}',
            headers={"content-type": "application/json"},
        )
        key = "abc123def456"
        _write_cache(tmp_path, key, entry)
        result = _read_cache(tmp_path, key, ttl=3600)
        assert result is not None
        assert result.url == entry.url
        assert result.status_code == 200

    def test_expired_cache(self, tmp_path: Path) -> None:
        entry = CacheEntry(
            url="https://example.com/old",
            method="GET",
            fetched_at="2020-01-01T00:00:00+00:00",
            status_code=200,
            response_text="old data",
            headers={},
        )
        key = "expired_key"
        _write_cache(tmp_path, key, entry)
        result = _read_cache(tmp_path, key, ttl=3600)
        assert result is None

    def test_corrupt_cache_file(self, tmp_path: Path) -> None:
        key = "corrupt_key"
        path = tmp_path / key[:2] / f"{key}.json"
        path.parent.mkdir(parents=True)
        path.write_text("not valid json!!!", encoding="utf-8")
        result = _read_cache(tmp_path, key, ttl=3600)
        assert result is None
        # File should be cleaned up
        assert not path.exists()

    def test_missing_cache(self, tmp_path: Path) -> None:
        result = _read_cache(tmp_path, "nonexistent_key", ttl=3600)
        assert result is None


# ---------------------------------------------------------------------------
# CachedResponse
# ---------------------------------------------------------------------------


class TestCachedResponse:
    def test_json_body_valid(self) -> None:
        resp = CachedResponse(
            status_code=200,
            text='{"key": "value"}',
            fetched_at=datetime.now(UTC).isoformat(),
            from_cache=False,
        )
        body = resp.json_body()
        assert body == {"key": "value"}

    def test_json_body_invalid(self) -> None:
        resp = CachedResponse(
            status_code=200,
            text="not json",
            fetched_at=datetime.now(UTC).isoformat(),
            from_cache=False,
        )
        with pytest.raises(json.JSONDecodeError):
            resp.json_body()


# ---------------------------------------------------------------------------
# CachedHTTPClient — fetch behavior
# ---------------------------------------------------------------------------


class TestCachedHTTPClientFetch:
    @respx.mock
    async def test_fetch_cache_miss(self, tmp_path: Path) -> None:
        """First fetch should hit the network and cache the response."""
        url = "https://api.example.com/data"
        respx.get(url).mock(return_value=httpx.Response(200, text='{"result": 1}'))

        async with CachedHTTPClient(cache_dir=tmp_path, rate_limit_delay=0) as client:
            client._robots_cache["api.example.com"] = None
            resp = await client.fetch(url)

        assert resp.status_code == 200
        assert resp.from_cache is False
        assert resp.json_body() == {"result": 1}

    @respx.mock
    async def test_fetch_cache_hit(self, tmp_path: Path) -> None:
        """Second fetch should return from cache without network call."""
        url = "https://api.example.com/data"
        route = respx.get(url).mock(return_value=httpx.Response(200, text="hello"))

        async with CachedHTTPClient(cache_dir=tmp_path, rate_limit_delay=0) as client:
            client._robots_cache["api.example.com"] = None
            resp1 = await client.fetch(url)
            resp2 = await client.fetch(url)

        assert resp1.from_cache is False
        assert resp2.from_cache is True
        assert resp2.text == "hello"
        assert route.call_count == 1

    @respx.mock
    async def test_fetch_http_error_graceful(self, tmp_path: Path) -> None:
        """HTTP errors should return status_code=0 instead of raising."""
        url = "https://api.example.com/fail"
        respx.get(url).mock(side_effect=httpx.ConnectError("connection refused"))

        async with CachedHTTPClient(cache_dir=tmp_path, rate_limit_delay=0) as client:
            client._robots_cache["api.example.com"] = None
            resp = await client.fetch(url)

        assert resp.status_code == 0
        assert resp.from_cache is False
        assert resp.text == ""


# ---------------------------------------------------------------------------
# robots.txt
# ---------------------------------------------------------------------------


class TestRobotsTxt:
    @respx.mock
    async def test_blocked_by_robots(self, tmp_path: Path) -> None:
        """URLs disallowed by robots.txt should return status_code=0."""
        robots_text = "User-agent: *\nDisallow: /secret/"
        respx.get("https://example.com/robots.txt").mock(
            return_value=httpx.Response(200, text=robots_text)
        )

        async with CachedHTTPClient(cache_dir=tmp_path, rate_limit_delay=0) as client:
            resp = await client.fetch("https://example.com/secret/data")

        assert resp.status_code == 0

    @respx.mock
    async def test_allowed_by_robots(self, tmp_path: Path) -> None:
        """URLs allowed by robots.txt should proceed normally."""
        robots_text = "User-agent: *\nDisallow: /secret/"
        respx.get("https://example.com/robots.txt").mock(
            return_value=httpx.Response(200, text=robots_text)
        )
        respx.get("https://example.com/public/data").mock(
            return_value=httpx.Response(200, text="public data")
        )

        async with CachedHTTPClient(cache_dir=tmp_path, rate_limit_delay=0) as client:
            resp = await client.fetch("https://example.com/public/data")

        assert resp.status_code == 200
        assert resp.text == "public data"

    @respx.mock
    async def test_robots_fetch_failure_allows_all(self, tmp_path: Path) -> None:
        """If robots.txt can't be fetched, allow all requests."""
        respx.get("https://example.com/robots.txt").mock(
            side_effect=httpx.ConnectError("timeout")
        )
        respx.get("https://example.com/data").mock(
            return_value=httpx.Response(200, text="ok")
        )

        async with CachedHTTPClient(cache_dir=tmp_path, rate_limit_delay=0) as client:
            resp = await client.fetch("https://example.com/data")

        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class TestRateLimiting:
    @respx.mock
    async def test_rate_limit_enforced(self, tmp_path: Path) -> None:
        """Consecutive requests to the same host should be delayed."""
        url1 = "https://api.example.com/a"
        url2 = "https://api.example.com/b"
        respx.get(url1).mock(return_value=httpx.Response(200, text="a"))
        respx.get(url2).mock(return_value=httpx.Response(200, text="b"))

        delay = 0.3
        async with CachedHTTPClient(cache_dir=tmp_path, rate_limit_delay=delay) as client:
            client._robots_cache["api.example.com"] = None
            t0 = time.monotonic()
            await client.fetch(url1)
            await client.fetch(url2)
            elapsed = time.monotonic() - t0

        # Should take at least `delay` seconds due to rate limiting
        assert elapsed >= delay * 0.9  # allow 10% tolerance


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------


class TestCacheManagement:
    def test_stats_empty(self, tmp_path: Path) -> None:
        stats = get_cache_stats(cache_dir=tmp_path)
        assert stats["total_files"] == 0
        assert stats["total_size_bytes"] == 0

    def test_stats_with_files(self, tmp_path: Path) -> None:
        entry = CacheEntry(
            url="https://example.com/test",
            method="GET",
            fetched_at=datetime.now(UTC).isoformat(),
            status_code=200,
            response_text="hello",
            headers={},
        )
        _write_cache(tmp_path, "aabbcc", entry)
        _write_cache(tmp_path, "ddeeff", entry)

        stats = get_cache_stats(cache_dir=tmp_path)
        assert stats["total_files"] == 2
        assert stats["total_size_bytes"] > 0
        assert "example.com" in stats["hosts"]

    def test_clear_all(self, tmp_path: Path) -> None:
        entry = CacheEntry(
            url="https://example.com/test",
            method="GET",
            fetched_at=datetime.now(UTC).isoformat(),
            status_code=200,
            response_text="hello",
            headers={},
        )
        _write_cache(tmp_path, "aabbcc", entry)
        deleted = clear_cache(cache_dir=tmp_path)
        assert deleted == 1
        assert get_cache_stats(cache_dir=tmp_path)["total_files"] == 0

    def test_clear_by_host(self, tmp_path: Path) -> None:
        entry1 = CacheEntry(
            url="https://example.com/test",
            method="GET",
            fetched_at=datetime.now(UTC).isoformat(),
            status_code=200,
            response_text="hello",
            headers={},
        )
        entry2 = CacheEntry(
            url="https://other.com/test",
            method="GET",
            fetched_at=datetime.now(UTC).isoformat(),
            status_code=200,
            response_text="world",
            headers={},
        )
        _write_cache(tmp_path, "aabbcc", entry1)
        _write_cache(tmp_path, "ddeeff", entry2)

        deleted = clear_cache(cache_dir=tmp_path, host="example.com")
        assert deleted == 1
        stats = get_cache_stats(cache_dir=tmp_path)
        assert stats["total_files"] == 1
        assert "other.com" in stats["hosts"]

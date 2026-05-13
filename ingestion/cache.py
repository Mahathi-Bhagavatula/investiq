"""Disk-cached HTTP wrapper — all external requests route through here.

Features:
- Disk-backed cache with configurable TTL per source
- Rate limiting (0.5-1s between requests per domain)
- Honest User-Agent identification
- Graceful degradation on fetch failure (returns CachedResponse with status_code=0)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import urllib.robotparser
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CACHE_DIR = Path("data/cache")

USER_AGENT = (
    "InvestIQ/0.1 (portfolio research project; "
    "+https://github.com/mahathi/investiq) Python/httpx"
)

SOURCE_TTL: dict[str, int] = {
    "screener.in": 86400,       # 24 hours
    "moneycontrol.com": 21600,  # 6 hours
    "nseindia.com": 21600,      # 6 hours
    "bseindia.com": 21600,      # 6 hours
    "sec.gov": 2592000,         # 30 days
    "yahoo": 3600,              # 1 hour (matches finance.yahoo.com etc.)
    "researchbytes.com": 86400, # 24 hours
}

DEFAULT_TTL = 3600  # 1 hour

DEFAULT_RATE_LIMIT_DELAY = 1.0

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class CacheEntry(BaseModel):
    """On-disk JSON format for a cached HTTP response."""

    url: str
    method: str
    fetched_at: str
    status_code: int
    response_text: str
    headers: dict[str, str]


class CachedResponse(BaseModel, frozen=True):
    """Public API: what callers receive from CachedHTTPClient.fetch()."""

    status_code: int
    text: str
    fetched_at: str
    from_cache: bool

    def json_body(self) -> Any:
        """Parse response text as JSON. Raises ValueError on invalid JSON."""
        return json.loads(self.text)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _compute_cache_key(method: str, url: str, **kwargs: Any) -> str:
    """SHA256 hash of method + url + sorted params + body for deterministic keys."""
    parts = [method.upper(), url]

    params = kwargs.get("params")
    if params:
        if isinstance(params, dict):
            parts.append(json.dumps(sorted(params.items())))
        else:
            parts.append(str(params))

    body = kwargs.get("data") or kwargs.get("content") or kwargs.get("json")
    if body:
        if isinstance(body, dict):
            parts.append(json.dumps(body, sort_keys=True))
        else:
            parts.append(str(body))

    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()


def _cache_path(cache_dir: Path, cache_key: str) -> Path:
    """Return the file path for a given cache key, using first 2 chars as subdirectory."""
    return cache_dir / cache_key[:2] / f"{cache_key}.json"


def _get_ttl_for_url(url: str) -> int:
    """Return TTL in seconds based on domain substring matching."""
    lower = url.lower()
    for domain, ttl in SOURCE_TTL.items():
        if domain in lower:
            return ttl
    return DEFAULT_TTL


def _extract_host(url: str) -> str:
    """Extract hostname from a URL."""
    parsed = urlparse(url)
    return parsed.hostname or ""


def _read_cache(cache_dir: Path, cache_key: str, ttl: int) -> CacheEntry | None:
    """Read a cached entry if it exists and hasn't expired."""
    path = _cache_path(cache_dir, cache_key)
    if not path.exists():
        return None

    try:
        raw = path.read_text(encoding="utf-8")
        entry = CacheEntry.model_validate_json(raw)
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        logger.warning("Corrupt cache file %s, removing: %s", path, exc)
        path.unlink(missing_ok=True)
        return None

    fetched = datetime.fromisoformat(entry.fetched_at)
    age = (datetime.now(UTC) - fetched).total_seconds()
    if age > ttl:
        logger.debug("Cache expired for %s (age=%.0fs, ttl=%ds)", entry.url, age, ttl)
        return None

    return entry


def _write_cache(cache_dir: Path, cache_key: str, entry: CacheEntry) -> None:
    """Write a cache entry to disk."""
    path = _cache_path(cache_dir, cache_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(entry.model_dump_json(indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# CachedHTTPClient
# ---------------------------------------------------------------------------


class CachedHTTPClient:
    """Async HTTP client with disk caching, rate limiting, and robots.txt compliance."""

    def __init__(
        self,
        cache_dir: Path = CACHE_DIR,
        rate_limit_delay: float = DEFAULT_RATE_LIMIT_DELAY,
    ) -> None:
        self.cache_dir = cache_dir
        self.rate_limit_delay = rate_limit_delay
        self._client: httpx.AsyncClient | None = None
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._last_request_time: dict[str, float] = {}
        self._robots_cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    async def __aenter__(self) -> CachedHTTPClient:
        self._client = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT},
            timeout=30.0,
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def fetch(
        self,
        url: str,
        method: str = "GET",
        **kwargs: Any,
    ) -> CachedResponse:
        """Fetch a URL with caching, rate limiting, and robots.txt checks."""
        cache_key = _compute_cache_key(method, url, **kwargs)
        ttl = _get_ttl_for_url(url)

        # 1. Check cache
        cached = _read_cache(self.cache_dir, cache_key, ttl)
        if cached is not None:
            logger.debug("Cache hit for %s", url)
            return CachedResponse(
                status_code=cached.status_code,
                text=cached.response_text,
                fetched_at=cached.fetched_at,
                from_cache=True,
            )

        # 2. Check robots.txt
        if not await self._is_allowed_by_robots(url):
            logger.warning("Blocked by robots.txt: %s", url)
            return CachedResponse(
                status_code=0,
                text="",
                fetched_at=datetime.now(UTC).isoformat(),
                from_cache=False,
            )

        # 3. Rate limit
        host = _extract_host(url)
        await self._rate_limit(host)

        # 4. Fetch
        return await self._do_fetch(url, method, cache_key, **kwargs)

    async def _do_fetch(
        self,
        url: str,
        method: str,
        cache_key: str,
        **kwargs: Any,
    ) -> CachedResponse:
        """Execute the HTTP request, write cache, return response."""
        assert self._client is not None, "Client not initialized — use async with"

        try:
            response = await self._client.request(method, url, **kwargs)
            now = datetime.now(UTC).isoformat()

            entry = CacheEntry(
                url=url,
                method=method.upper(),
                fetched_at=now,
                status_code=response.status_code,
                response_text=response.text,
                headers=dict(response.headers),
            )
            _write_cache(self.cache_dir, cache_key, entry)

            return CachedResponse(
                status_code=response.status_code,
                text=response.text,
                fetched_at=now,
                from_cache=False,
            )
        except httpx.HTTPError as exc:
            logger.error("HTTP error fetching %s: %s", url, exc)
            return CachedResponse(
                status_code=0,
                text="",
                fetched_at=datetime.now(UTC).isoformat(),
                from_cache=False,
            )

    async def _rate_limit(self, host: str) -> None:
        """Enforce per-host rate limiting with semaphore + delay."""
        if host not in self._semaphores:
            self._semaphores[host] = asyncio.Semaphore(1)

        async with self._semaphores[host]:
            last = self._last_request_time.get(host, 0.0)
            elapsed = time.monotonic() - last
            if elapsed < self.rate_limit_delay:
                await asyncio.sleep(self.rate_limit_delay - elapsed)
            self._last_request_time[host] = time.monotonic()

    async def _is_allowed_by_robots(self, url: str) -> bool:
        """Check if the URL is allowed by the host's robots.txt."""
        host = _extract_host(url)
        if host not in self._robots_cache:
            await self._fetch_robots_txt(host, url)

        parser = self._robots_cache.get(host)
        if parser is None:
            return True  # No robots.txt or fetch failed — allow

        return parser.can_fetch(USER_AGENT, url)

    async def _fetch_robots_txt(self, host: str, sample_url: str) -> None:
        """Fetch and parse robots.txt for a host. Bypasses cache/rate-limit."""
        assert self._client is not None, "Client not initialized — use async with"

        parsed = urlparse(sample_url)
        robots_url = f"{parsed.scheme}://{host}/robots.txt"

        try:
            response = await self._client.get(robots_url)
            if response.status_code == 200:
                parser = urllib.robotparser.RobotFileParser()
                parser.parse(response.text.splitlines())
                self._robots_cache[host] = parser
                return
        except httpx.HTTPError as exc:
            logger.debug("Could not fetch robots.txt for %s: %s", host, exc)

        self._robots_cache[host] = None  # Allow all on failure


# ---------------------------------------------------------------------------
# Cache management functions (for CLI)
# ---------------------------------------------------------------------------


def get_cache_stats(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Return statistics about the cache: file count, total size, per-host breakdown."""
    stats: dict[str, Any] = {
        "total_files": 0,
        "total_size_bytes": 0,
        "hosts": {},
    }

    if not cache_dir.exists():
        return stats

    for path in cache_dir.rglob("*.json"):
        stats["total_files"] += 1
        size = path.stat().st_size
        stats["total_size_bytes"] += size

        try:
            entry = CacheEntry.model_validate_json(path.read_text(encoding="utf-8"))
            host = _extract_host(entry.url)
        except (json.JSONDecodeError, ValueError, OSError):
            host = "unknown"

        host_stats = stats["hosts"].setdefault(host, {"files": 0, "size_bytes": 0})
        host_stats["files"] += 1
        host_stats["size_bytes"] += size

    return stats


def clear_cache(cache_dir: Path = CACHE_DIR, host: str | None = None) -> int:
    """Delete cache files, optionally filtered by host. Returns count of deleted files."""
    if not cache_dir.exists():
        return 0

    deleted = 0
    for path in list(cache_dir.rglob("*.json")):
        if host is not None:
            try:
                entry = CacheEntry.model_validate_json(path.read_text(encoding="utf-8"))
                if host.lower() not in _extract_host(entry.url).lower():
                    continue
            except (json.JSONDecodeError, ValueError, OSError):
                continue

        path.unlink(missing_ok=True)
        deleted += 1

    # Clean up empty subdirectories
    for subdir in list(cache_dir.iterdir()):
        if subdir.is_dir() and not any(subdir.iterdir()):
            subdir.rmdir()

    return deleted

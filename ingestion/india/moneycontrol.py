"""MoneyControl news scraper — recent news and market commentary.

Scrapes public news pages on moneycontrol.com for a given company.
Rate-limited to 1 RPS and cached for 6 hours via the shared cache layer.

URL pattern: https://www.moneycontrol.com/news/tags/{slug}.html
  - The slug is derived from the company name: lowercase, spaces → hyphens,
    common suffixes stripped (Ltd, Limited, Inc).
  - Example: "Reliance Industries Limited" → "reliance-industries"

Usage note: This module is for personal portfolio research only. Production
use would require MoneyControl's licensed API or other licensed news feeds.
We respect robots.txt and rate-limit aggressively.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime

from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel

from ingestion.cache import CachedHTTPClient

logger = logging.getLogger(__name__)

MC_BASE = "https://www.moneycontrol.com"

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class NewsItem(BaseModel, frozen=True):
    """A single news article from MoneyControl."""

    title: str
    summary: str = ""
    date: str = ""
    url: str = ""
    source: str = "MoneyControl"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ticker_from_entity_id(entity_id: str) -> str:
    """Extract the bare ticker from an entity_id like 'IN-NSE:RELIANCE'."""
    if ":" in entity_id:
        return entity_id.split(":", 1)[1]
    return entity_id


def _name_to_slug(name: str) -> str:
    """Convert a company name to a MoneyControl URL slug.

    "Reliance Industries Limited" → "reliance-industries"
    "Tata Consultancy Services Limited" → "tata-consultancy-services"
    """
    cleaned = name.lower().strip()
    # Strip common corporate suffixes
    for suffix in (" limited", " ltd.", " ltd", " inc.", " inc", " corporation", " corp."):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    # Replace non-alphanumeric with hyphens, collapse multiples
    slug = re.sub(r"[^a-z0-9]+", "-", cleaned)
    return slug.strip("-")


def _parse_article_date(text: str) -> str:
    """Parse various MoneyControl date formats into ISO date string."""
    text = text.strip()
    # Common formats: "January 15, 2025 10:30 AM IST", "Jan 15, 2025", "2025-01-15"
    for fmt in (
        "%B %d, %Y %I:%M %p",
        "%B %d, %Y %I:%M %p IST",
        "%b %d, %Y %I:%M %p",
        "%b %d, %Y",
        "%B %d, %Y",
        "%Y-%m-%d",
        "%d %b %Y",
    ):
        try:
            return datetime.strptime(text.replace(" IST", "").strip(), fmt).date().isoformat()
        except ValueError:
            continue
    # Fallback: try to find a date-like pattern
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return text


def _extract_news_items(soup: BeautifulSoup) -> list[NewsItem]:
    """Extract news items from a MoneyControl news listing page.

    MoneyControl uses various layouts. We try multiple structural selectors.
    """
    items: list[NewsItem] = []

    # Strategy 1: List items with heading + paragraph structure
    for li in soup.find_all("li", class_=lambda c: c and "clearfix" in str(c)):
        item = _parse_news_li(li)
        if item:
            items.append(item)

    # Strategy 2: Article cards / divs with h2/h3 headings
    if not items:
        for container in soup.find_all(["div", "article"], class_=True):
            heading = container.find(["h2", "h3"])
            if not heading:
                continue
            link = heading.find("a")
            if not link:
                continue

            title = link.get_text(strip=True)
            href = link.get("href", "")
            if not title or not href:
                continue

            summary = ""
            p_tag = container.find("p")
            if p_tag:
                summary = p_tag.get_text(strip=True)

            date_str = ""
            date_span = container.find("span", class_=lambda c: c and "date" in str(c).lower())
            if not date_span:
                date_span = container.find("span", class_=lambda c: c and "time" in str(c).lower())
            if date_span:
                date_str = _parse_article_date(date_span.get_text(strip=True))

            url = str(href)
            if url and not url.startswith("http"):
                url = f"{MC_BASE}{url}"

            items.append(NewsItem(title=title, summary=summary, date=date_str, url=url))

    # Strategy 3: Simple heading + link scan (last resort)
    if not items:
        for heading in soup.find_all(["h2", "h3"]):
            link = heading.find("a")
            if link:
                title = link.get_text(strip=True)
                href = str(link.get("href", ""))
                if title and href and "moneycontrol" in href.lower():
                    if not href.startswith("http"):
                        href = f"{MC_BASE}{href}"
                    items.append(NewsItem(title=title, url=href))

    return items


def _parse_news_li(li: Tag) -> NewsItem | None:
    """Parse a single <li> news item from MoneyControl listing."""
    heading = li.find(["h2", "h3", "a"])
    if not heading:
        return None

    link = heading if heading.name == "a" else heading.find("a")
    if not link:
        return None

    title = link.get_text(strip=True)
    href = str(link.get("href", ""))
    if not title:
        return None

    if href and not href.startswith("http"):
        href = f"{MC_BASE}{href}"

    summary = ""
    p_tag = li.find("p")
    if p_tag:
        summary = p_tag.get_text(strip=True)

    date_str = ""
    date_el = li.find("span", class_=lambda c: c and "date" in str(c).lower())
    if date_el:
        date_str = _parse_article_date(date_el.get_text(strip=True))

    return NewsItem(title=title, summary=summary, date=date_str, url=href)


def _extract_article_body(soup: BeautifulSoup) -> str:
    """Extract the main article text from a MoneyControl article page."""
    # Strategy 1: article body div
    body = soup.find("div", class_=lambda c: c and "article_content" in str(c).lower())
    if not body:
        body = soup.find("div", class_=lambda c: c and "content_wrapper" in str(c).lower())
    if not body:
        body = soup.find("div", id=lambda i: i and "article" in str(i).lower())
    if not body:
        # Strategy 2: largest block of <p> tags
        body = soup.find("article")

    if body:
        paragraphs = body.find_all("p")
        text = "\n\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
        return text

    # Fallback: grab all <p> tags from page
    all_p = soup.find_all("p")
    paragraphs = [p.get_text(strip=True) for p in all_p if len(p.get_text(strip=True)) > 50]
    return "\n\n".join(paragraphs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_recent_news(entity_id: str, days: int = 30) -> list[NewsItem]:
    """Fetch recent news articles for an Indian company from MoneyControl.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").
        days: Number of days to look back (used for display context; the tag
            page shows the most recent articles regardless).

    Returns:
        List of NewsItem models with title, summary, date, and URL.

    Note:
        For personal/portfolio research use only. Production use would require
        MoneyControl's licensed API or other licensed news feeds.
    """
    ticker = _ticker_from_entity_id(entity_id)
    slug = _name_to_slug(ticker)

    # MoneyControl tag pages use company name slugs
    url = f"{MC_BASE}/news/tags/{slug}.html"

    async with CachedHTTPClient() as client:
        resp = await client.fetch(url)

    if resp.status_code == 0 or not resp.text.strip():
        logger.warning("Failed to fetch MoneyControl news for %s (slug=%s)", ticker, slug)
        return []

    if resp.status_code == 404:
        logger.info("No MoneyControl tag page found for slug: %s", slug)
        return []

    soup = BeautifulSoup(resp.text, "lxml")
    items = _extract_news_items(soup)

    if not items:
        logger.info("No news items parsed from MoneyControl for %s", ticker)

    return items


async def fetch_news_article(url: str) -> str:
    """Fetch and return the body text of a MoneyControl article.

    Args:
        url: Full URL of the MoneyControl article page.

    Returns:
        Plain text of the article body. Empty string on failure.

    Note:
        For personal/portfolio research use only.
    """
    if not url:
        return ""

    async with CachedHTTPClient() as client:
        resp = await client.fetch(url)

    if resp.status_code == 0 or not resp.text.strip():
        logger.warning("Failed to fetch article: %s", url)
        return ""

    soup = BeautifulSoup(resp.text, "lxml")
    return _extract_article_body(soup)

from html.parser import HTMLParser
import ipaddress
import logging
import re
from typing import Optional
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

URL_REGEX = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
MAX_PAGE_CHARS = 4000


class LinkFetchError(Exception):
    """Raised when fetching or parsing a web link fails."""


class _ReadableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        elif lower == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "noscript", "svg"} and self._skip_depth > 0:
            self._skip_depth -= 1
        elif lower == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        elif self._skip_depth == 0:
            self.text_parts.append(cleaned)


def extract_first_url(text: str) -> Optional[str]:
    match = URL_REGEX.search(text or "")
    if not match:
        return None
    return match.group(0).rstrip(".,);!")


def _is_safe_public_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False

    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        return False

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


async def fetch_webpage_text(
    url: str,
    http_client: Optional[httpx.AsyncClient] = None,
) -> tuple[str, str]:
    """Fetch a public webpage and return (title, cleaned_text)."""
    if not _is_safe_public_url(url):
        raise LinkFetchError("Blocked non-public or invalid URL.")

    headers = {"User-Agent": "WhatsAppSecondBrainBot/1.0"}
    try:
        if http_client is not None:
            response = await http_client.get(url, headers=headers, follow_redirects=True)
        else:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, headers=headers, follow_redirects=True)
        response.raise_for_status()
        html = response.text
    except httpx.HTTPError as exc:
        logger.warning("Failed to fetch URL %s: %s", url, exc)
        raise LinkFetchError(f"Could not fetch webpage: {exc}") from exc

    parser = _ReadableTextParser()
    parser.feed(html)
    title = " ".join(parser.title_parts).strip()
    body = " ".join(parser.text_parts).strip()[:MAX_PAGE_CHARS]
    return title, body

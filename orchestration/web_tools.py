"""Web search and page fetch.

The original design forbade all network access at answer time and called that
privacy. In practice it meant a local model with a 2024 knowledge cutoff had to
guess at error messages, package versions and kernel options — the exact
questions a machine assistant is asked. Looking something up is a read, not a
disclosure: what leaves this machine is a search query the user asked for,
addressed to a public search engine, in the same way typing it into a browser
would.

What is *not* sent is everything else. The tools here take a query or a URL and
nothing more. Nothing reads the index, the conversation or the filesystem on
their way out, so retrieved file contents cannot ride along with a search.

Standard library only (``urllib``): no API keys, no accounts, no third-party
client to audit. That constraint is why search is a *chain* of providers rather
than one call. Key-free search is unreliable by nature — the HTML endpoints
serve a challenge page to traffic they dislike, and the open APIs rate-limit by
IP — so ARIA tries several and uses the first that answers:

    DuckDuckGo HTML     general web results, when it is not challenging us
    Mojeek HTML         an independent index, usually tolerant of plain clients
    Stack Exchange API  Ask Ubuntu / Unix & SE / Stack Overflow — the corpus that
                        actually answers Linux questions, no key required
    Wikipedia API       general facts, always available

Each result says which provider produced it, so an answer built on a search can
be traced. If every provider fails the tool says so plainly instead of returning
an empty list that reads like "nothing exists about this".
"""

from __future__ import annotations

import gzip
import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

_USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/125.0 Safari/537.36")
_TIMEOUT = 20
_MAX_BYTES = 2 * 1024 * 1024          # a page beyond this is not worth reading
_MAX_TEXT_CHARS = 8_000               # what actually fits usefully in context

# DuckDuckGo's HTML endpoint needs no key and returns plain markup. The lite
# endpoint is the fallback when the main one rate-limits.
_SEARCH_ENDPOINTS = (
    "https://html.duckduckgo.com/html/?q={q}",
    "https://lite.duckduckgo.com/lite/?q={q}",
)

_RESULT_LINK = re.compile(
    r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>',
    re.DOTALL)
_RESULT_SNIPPET = re.compile(
    r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(?P<snippet>.*?)</a>', re.DOTALL)
_LITE_LINK = re.compile(r'<a[^>]+class="result-link"[^>]+href="(?P<url>[^"]+)"[^>]*>'
                        r'(?P<title>.*?)</a>', re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
_SCRIPT_STYLE = re.compile(r"<(script|style|noscript)\b.*?</\1>", re.DOTALL | re.IGNORECASE)
_WS = re.compile(r"[ \t\r\f\v]+")
_BLANKS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    provider: str = ""


class WebError(RuntimeError):
    """Raised when the network step itself fails (offline, blocked, timeout)."""


def _get(url: str, *, data: bytes | None = None) -> str:
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip",
    }
    if data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    request = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
            raw = response.read(_MAX_BYTES)
            if response.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            charset = response.headers.get_content_charset() or "utf-8"
            return raw.decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        raise WebError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).netloc}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise WebError(f"could not reach {urllib.parse.urlsplit(url).netloc}: {exc}") from exc


def _clean(fragment: str) -> str:
    return html.unescape(_TAG.sub("", fragment)).strip()


def _unwrap_ddg(url: str) -> str:
    """DuckDuckGo wraps results in a redirect; recover the real destination."""
    if "duckduckgo.com/l/" not in url:
        return url if url.startswith("http") else "https:" + url
    query = urllib.parse.urlsplit(url).query
    target = urllib.parse.parse_qs(query).get("uddg")
    return target[0] if target else url


def search(query: str, *, limit: int = 5) -> list[SearchHit]:
    """Search the web and return the top results from the first provider that answers."""
    failures: list[str] = []
    for provider in (_search_duckduckgo, _search_mojeek, _search_stackexchange,
                     _search_wikipedia):
        try:
            hits = provider(query, limit)
        except WebError as exc:
            failures.append(f"{provider.__name__.removeprefix('_search_')}: {exc}")
            continue
        except Exception as exc:            # a parser tripping is not fatal
            failures.append(f"{provider.__name__.removeprefix('_search_')}: {exc}")
            continue
        if hits:
            return hits
        failures.append(f"{provider.__name__.removeprefix('_search_')}: no results")
    raise WebError("no search provider answered — " + "; ".join(failures))


def _search_duckduckgo(query: str, limit: int) -> list[SearchHit]:
    encoded = urllib.parse.quote_plus(query)
    for template in _SEARCH_ENDPOINTS:
        body = _get(template.format(q=encoded))
        hits = _parse_ddg(body, limit)
        if hits:
            return hits
    # A GET that returns the landing page usually still works as a form POST.
    body = _get("https://html.duckduckgo.com/html/",
                data=urllib.parse.urlencode({"q": query}).encode())
    return _parse_ddg(body, limit)


def _parse_ddg(body: str, limit: int) -> list[SearchHit]:
    snippets = [_clean(m.group("snippet")) for m in _RESULT_SNIPPET.finditer(body)]
    hits: list[SearchHit] = []
    matches = list(_RESULT_LINK.finditer(body)) or list(_LITE_LINK.finditer(body))
    for index, match in enumerate(matches[:limit]):
        hits.append(SearchHit(
            title=_clean(match.group("title")),
            url=_unwrap_ddg(match.group("url")),
            snippet=snippets[index] if index < len(snippets) else "",
            provider="duckduckgo",
        ))
    return hits


_MOJEEK_RESULT = re.compile(
    r'<a[^>]+href="(?P<url>https?://[^"]+)"[^>]*class="ob"[^>]*>(?P<title>.*?)</a>'
    r'|<h2>\s*<a[^>]+href="(?P<url2>[^"]+)"[^>]*>(?P<title2>.*?)</a>', re.DOTALL)


def _search_mojeek(query: str, limit: int) -> list[SearchHit]:
    body = _get("https://www.mojeek.com/search?q=" + urllib.parse.quote_plus(query))
    hits: list[SearchHit] = []
    for match in _MOJEEK_RESULT.finditer(body):
        url = match.group("url") or match.group("url2") or ""
        title = _clean(match.group("title") or match.group("title2") or "")
        if not url.startswith("http") or not title:
            continue
        hits.append(SearchHit(title=title, url=url, provider="mojeek"))
        if len(hits) >= limit:
            break
    return hits


# The Stack Exchange sites worth searching for a machine question, in the order
# a Linux problem is most likely to be answered.
_SE_SITES = ("askubuntu", "unix", "superuser", "stackoverflow")


def _search_stackexchange(query: str, limit: int) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for site in _SE_SITES:
        url = ("https://api.stackexchange.com/2.3/search/advanced"
               "?order=desc&sort=relevance&pagesize=5&site=" + site
               + "&q=" + urllib.parse.quote_plus(query))
        payload = json.loads(_get(url))
        for item in payload.get("items", []):
            answered = "answered" if item.get("is_answered") else "unanswered"
            hits.append(SearchHit(
                title=html.unescape(item.get("title", "")),
                url=item.get("link", ""),
                snippet=f"{site} · score {item.get('score', 0)} · {answered}",
                provider="stackexchange"))
            if len(hits) >= limit:
                return hits
        if hits:
            return hits
    return hits


def _search_wikipedia(query: str, limit: int) -> list[SearchHit]:
    url = ("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
           f"&srlimit={limit}&srsearch=" + urllib.parse.quote_plus(query))
    payload = json.loads(_get(url))
    hits = []
    for item in payload.get("query", {}).get("search", []):
        title = item.get("title", "")
        hits.append(SearchHit(
            title=title,
            url="https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            snippet=_clean(item.get("snippet", "")),
            provider="wikipedia"))
    return hits


def fetch(url: str, *, max_chars: int = _MAX_TEXT_CHARS) -> str:
    """Fetch a page and return its readable text."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise WebError(f"only http and https URLs can be fetched (got '{parsed.scheme}')")
    body = _get(url)
    text = html_to_text(body)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n… [page truncated at {max_chars} characters]"
    return text


def html_to_text(body: str) -> str:
    """Strip markup down to readable prose, keeping paragraph breaks."""
    body = _SCRIPT_STYLE.sub(" ", body)
    body = re.sub(r"<(br|/p|/div|/li|/h[1-6]|/tr)\s*/?>", "\n", body, flags=re.IGNORECASE)
    text = html.unescape(_TAG.sub("", body))
    text = _WS.sub(" ", text)
    return _BLANKS.sub("\n\n", text).strip()


def render_results(hits: list[SearchHit]) -> str:
    if not hits:
        return "(no results)"
    lines = []
    for index, hit in enumerate(hits, 1):
        lines.append(f"[{index}] {hit.title}  ({hit.provider})\n    {hit.url}"
                     + (f"\n    {hit.snippet}" if hit.snippet else ""))
    return "\n".join(lines)

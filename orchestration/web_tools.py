"""Key-free public web research with a shared deadline and bounded page reads."""

from __future__ import annotations

import gzip
import http.client
import xml.etree.ElementTree as ET
import io
import ipaddress
import html
import json
import re
import socket
import ssl
import time
import urllib.parse
from dataclasses import dataclass

_USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/125.0 Safari/537.36")
RESEARCH_SECONDS = 12
_TIMEOUT = 3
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


def _public_host(url: str):
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    if (parsed.scheme not in ("https", "http") or parsed.username is not None
            or parsed.password is not None or parsed.port not in (None, 80, 443)
            or "." not in host or host.endswith((".local", ".localhost", ".internal"))
            or any(c in url for c in ("\r", "\n", "\\"))):
        raise WebError("only public HTTP(S) pages on standard ports are supported")
    return parsed


def _get(url: str, *, data: bytes | None = None, deadline: float) -> str:
    """Connect to the address we validated, including on each redirect."""
    headers = {"User-Agent": _USER_AGENT, "Accept-Encoding": "gzip",
               "Accept": "text/html,application/json", "Accept-Language": "en"}
    if data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    for _ in range(4):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise WebError("lookup deadline reached")
        try:
            parsed = _public_host(url)
            host = parsed.hostname
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global
                                    or ipaddress.ip_address(a[4][0]).is_multicast
                                    for a in addresses):
                raise WebError("the destination is not on the public internet")
            # A second hostname lookup could return a different address. The TLS
            # handshake still uses the original hostname for certificate checks.
            conn = http.client.HTTPConnection(host, port, timeout=min(_TIMEOUT, remaining))
            try:
                for _, _, _, _, address in addresses:
                    timeout = min(_TIMEOUT, deadline - time.monotonic())
                    if timeout <= 0:
                        break
                    try:
                        conn.sock = socket.create_connection(address[:2], timeout)
                        break
                    except OSError:
                        continue
                if conn.sock is None:
                    raise WebError("could not connect to the public destination")
                if parsed.scheme == "https":
                    conn.sock = ssl.create_default_context().wrap_socket(conn.sock, server_hostname=host)
                target = urllib.parse.urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
                conn.request("POST" if data else "GET", target, body=data, headers=headers)
                response = conn.getresponse()
                if response.status in (301, 302, 303, 307, 308):
                    location = response.getheader("Location")
                    if not location:
                        raise WebError("empty redirect")
                    url = urllib.parse.urljoin(url, location)
                    data = None
                    continue
                if response.status != 200:
                    raise WebError(f"HTTP {response.status} from {host}")
                raw = bytearray()
                while len(raw) < _MAX_BYTES and time.monotonic() < deadline:
                    chunk = response.read1(min(65536, _MAX_BYTES - len(raw)))
                    if not chunk:
                        break
                    raw.extend(chunk)
                if response.getheader("Content-Encoding") == "gzip":
                    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as zipped:
                        raw = zipped.read(_MAX_BYTES)
                return raw.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
            finally:
                conn.close()
        except (OSError, EOFError, http.client.HTTPException, ValueError, LookupError) as exc:
            raise WebError(f"could not read public page ({type(exc).__name__})") from exc
    raise WebError("too many redirects")


def _clean(fragment: str) -> str:
    return html.unescape(_TAG.sub("", fragment)).strip()


def _unwrap_ddg(url: str) -> str:
    """DuckDuckGo wraps results in a redirect; recover the real destination."""
    if "duckduckgo.com/l/" not in url:
        return url if url.startswith("http") else "https:" + url
    query = urllib.parse.urlsplit(url).query
    target = urllib.parse.parse_qs(query).get("uddg")
    return target[0] if target else url


def _query_terms(query: str) -> set[str]:
    stopwords = {"the", "a", "an", "and", "for", "what", "which", "who", "why", "how", "does", "did",
                 "are", "was", "can", "with", "from", "would", "could", "where", "when", "work",
                 "explain", "about", "latest", "current"}
    return set(re.findall(r"[a-z0-9]+", query.lower())) - stopwords


def _match_count(terms: set[str], text: str) -> int:
    return len(terms.intersection(re.findall(r"[a-z0-9]+", text.lower())))


def _required_matches(terms: set[str]) -> int:
    return max(1, min(len(terms), max(2, min(4, (len(terms) + 1) // 2))))


def search(query: str, *, limit: int = 5, deadline: float | None = None) -> list[SearchHit]:
    """Try another provider when the first one returns off-topic results."""
    deadline = deadline or time.monotonic() + RESEARCH_SECONDS
    failures: list[str] = []
    technical = re.search(r"\b(laptop|linux|ubuntu|python|screen|kernel|wifi|driver|git|usb)\b", query, re.I)
    providers = ((_search_stackexchange, _search_bing, _search_duckduckgo, _search_mojeek, _search_wikipedia)
                 if technical else (_search_summary, _search_bing, _search_wikipedia, _search_duckduckgo,
                                    _search_stackexchange, _search_mojeek))
    terms = _query_terms(query)
    required = _required_matches(terms)
    for provider in providers:
        try:
            if time.monotonic() >= deadline:
                break
            hits = provider(query, limit, min(deadline, time.monotonic() + 5))
            hits = [hit for hit in hits if _match_count(terms, hit.title + " " + hit.snippet) >= required]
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


def _search_summary(query: str, limit: int, deadline: float) -> list[SearchHit]:
    url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": 1, "skip_disambig": 1})
    data = json.loads(_get(url, deadline=deadline))
    if not (data.get("AbstractURL") and data.get("AbstractText")):
        return []
    return [SearchHit(data.get("Heading") or query, data["AbstractURL"], data["AbstractText"],
                      data.get("AbstractSource") or "DuckDuckGo Instant Answer")]


def _search_bing(query: str, limit: int, deadline: float) -> list[SearchHit]:
    url = "https://www.bing.com/search?" + urllib.parse.urlencode({"format": "rss", "q": query})
    body = _get(url, deadline=deadline)
    if "<!DOCTYPE" in body.upper():
        return []
    hits = []
    for item in ET.fromstring(body).findall("./channel/item"):
        title, link = item.findtext("title"), item.findtext("link")
        if title and link:
            hits.append(SearchHit(_clean(title), link, _clean(item.findtext("description") or ""), "bing"))
            if len(hits) >= limit:
                break
    return hits


def _search_duckduckgo(query: str, limit: int, deadline: float) -> list[SearchHit]:
    encoded = urllib.parse.quote_plus(query)
    for template in _SEARCH_ENDPOINTS:
        body = _get(template.format(q=encoded), deadline=deadline)
        hits = _parse_ddg(body, limit)
        if hits:
            return hits
    # A GET that returns the landing page usually still works as a form POST.
    body = _get("https://html.duckduckgo.com/html/",
                data=urllib.parse.urlencode({"q": query}).encode(), deadline=deadline)
    return _parse_ddg(body, limit)


def _parse_ddg(body: str, limit: int) -> list[SearchHit]:
    snippets = [_clean(m.group("snippet")) for m in _RESULT_SNIPPET.finditer(body)]
    hits: list[SearchHit] = []
    matches = list(_RESULT_LINK.finditer(body)) or list(_LITE_LINK.finditer(body))
    for index, match in enumerate(matches[:limit]):
        hits.append(SearchHit(
            title=_clean(match.group("title")),
            url=_unwrap_ddg(html.unescape(match.group("url"))),
            snippet=snippets[index] if index < len(snippets) else "",
            provider="duckduckgo",
        ))
    return hits


_MOJEEK_RESULT = re.compile(
    r'<a[^>]+href="(?P<url>https?://[^"]+)"[^>]*class="ob"[^>]*>(?P<title>.*?)</a>'
    r'|<h2>\s*<a[^>]+href="(?P<url2>[^"]+)"[^>]*>(?P<title2>.*?)</a>', re.DOTALL)


def _search_mojeek(query: str, limit: int, deadline: float) -> list[SearchHit]:
    body = _get("https://www.mojeek.com/search?q=" + urllib.parse.quote_plus(query), deadline=deadline)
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


def _search_stackexchange(query: str, limit: int, deadline: float) -> list[SearchHit]:
    hits: list[SearchHit] = []
    programming = re.search(r"\b(?:algorithm|binary|programming|python|javascript|java|numpy|sql|recursion)\b",
                            query, re.I)
    sites = ("stackoverflow", "superuser", "unix", "askubuntu") if programming else _SE_SITES
    for site in sites:
        url = ("https://api.stackexchange.com/2.3/search/advanced"
               "?order=desc&sort=relevance&accepted=True&pagesize=6&site=" + site
               + "&q=" + urllib.parse.quote_plus(query))
        items = json.loads(_get(url, deadline=deadline)).get("items", [])
        questions = {int(q["accepted_answer_id"]): q for q in items if q.get("accepted_answer_id")}
        if not questions:
            continue
        ids = ";".join(map(str, questions))
        answers_url = f"https://api.stackexchange.com/2.3/answers/{ids}?site={site}&filter=withbody"
        answers = {a["answer_id"]: a for a in json.loads(_get(answers_url, deadline=deadline)).get("items", [])}
        for aid, question in questions.items():
            answer = answers.get(aid, {})
            body = html_to_text(answer.get("body", ""))
            if body:
                hits.append(SearchHit(html.unescape(question["title"]), question["link"] + f"#{aid}",
                                      body[:900], "stackexchange"))
            if len(hits) >= limit:
                break
        if hits:
            break
    return hits


def _search_wikipedia(query: str, limit: int, deadline: float) -> list[SearchHit]:
    url = ("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
           f"&srlimit={limit}&srsearch=" + urllib.parse.quote_plus(query))
    payload = json.loads(_get(url, deadline=deadline))
    hits = []
    for item in payload.get("query", {}).get("search", []):
        title = item.get("title", "")
        hits.append(SearchHit(
            title=title,
            url="https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            snippet=_clean(item.get("snippet", "")),
            provider="wikipedia"))
    return hits


def fetch(url: str, *, max_chars: int = _MAX_TEXT_CHARS, deadline: float | None = None) -> str:
    """Fetch a page and return its readable text."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise WebError(f"only http and https URLs can be fetched (got '{parsed.scheme}')")
    body = _get(url, deadline=deadline or time.monotonic() + RESEARCH_SECONDS)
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
        lines.append(f"[{index}] {' '.join(hit.title.split())}  ({hit.provider})\n    {hit.url}"
                     + (f"\n    {' '.join(hit.snippet.split())}" if hit.snippet else ""))
    return "\n".join(lines)


# Public troubleshooting material is evidence for a diagnosis. Discard excerpts
# prescribing privileged changes that require a verified machine-specific cause.
_SYSTEM_CHANGE = re.compile(
    r"\b(?:disabl(?:e|ing)|delet(?:e|ing)|remov(?:e|ing)|chang(?:e|ing)|reset(?:ting)?|flush(?:ing)?)"
    r"\s+(?:[\w-]+\s+){0,4}(?:gateway|routes?|routing table|firewall|secure boot)\b|"
    r"\b(?:install|reinstall|upgrade|downgrade|roll back|uninstall|update|replace)\s+"
    r"(?:[\w-]+\s+){0,5}(?:drivers?|firmware|operating system|kernel|bios|packages?)\b|"
    r"\b(?:apt(?:-get)?|dnf|pip|pacman)\s+(?:install|remove|upgrade)\b|"
    r"\b(?:grub_cmdline|modprobe|initramfs|i915\.\w+|nomodeset|update-grub|"
    r"linux-(?:generic|image|headers)-|flash (?:the )?(?:bios|firmware))|"
    r"\b(?:upgrade|downgrade|reinstall|uninstall|replace|roll back|install|update)"
    r"\s+(?:the |your |a |an |graphics |display |gpu |new |latest )*"
    r"(?:kernel|firmware|bios|drivers?)\b|"
    r"\b(?:update|upgrade|reinstall|roll back) (?:it|them|the system|your system|the operating system)\b|"
    r"\b(?:driver|kernel|firmware|bios)\b[^.!?\n]{0,55}\b(?:and|then)\s+"
    r"(?:update|upgrade|reinstall|replace|roll back)\b", re.I)


def proposes_system_change(text: str) -> bool:
    return bool(_SYSTEM_CHANGE.search(text))


def research(query: str, *, limit: int = 3) -> str:
    """Return relevant excerpts and source URLs within a single lookup budget."""
    deadline = time.monotonic() + RESEARCH_SECONDS
    hits = search(query, limit=5, deadline=deadline)
    terms = _query_terms(query)
    required = _required_matches(terms)

    def overlap(text):
        return _match_count(terms, text)

    # A vendor- or release-specific workaround is poor evidence for a generic
    # symptom. Match applicability locally before a small model sees the text.
    platform_detail = re.compile(r"\b(?:intel|nvidia|amd|samsung|lenovo|dell|asus|hp|msi|imac|packardbell|logitech|realtek|thinkpad|"
                                 r"macbook|windows|ubuntu \d+(?:\.\d+)?|i915|\d{2}\.\d{2})\b", re.I)
    symptom = re.search(r"\b(?:flicker\w*|disconnect\w*|crash\w*|overheat\w*|freez\w*|"
                        r"stutter\w*|fail\w*|broken|not working|not detected|no sound)\b", query, re.I)
    evidence = []
    for hit in sorted(hits, key=lambda h: overlap(h.title + " " + h.snippet), reverse=True):
        qualifiers = platform_detail.findall(hit.title)
        if symptom and any(q.lower() not in query.lower() for q in qualifiers):
            continue
        if overlap(hit.title + " " + hit.snippet) < required:
            continue
        try:
            _public_host(hit.url)
        except (ValueError, WebError):
            continue
        excerpt = hit.snippet
        if hit.provider != "stackexchange" and (not evidence or len(excerpt) < 80):
            try:
                page = fetch(hit.url, max_chars=24000, deadline=deadline)
                lines = [line.strip() for line in page.splitlines() if len(line.strip()) >= 60]
                best = max(lines, key=overlap, default="")
                if overlap(best):
                    excerpt = best[:700]
            except WebError:
                pass
        if symptom and proposes_system_change(excerpt):
            continue
        if len(excerpt.strip()) < 45 or overlap(hit.title + " " + excerpt) < required:
            continue
        evidence.append(SearchHit(hit.title[:180], hit.url, excerpt[:700], hit.provider))
        if len(evidence) >= limit:
            break
    return render_results(evidence) if evidence else "No relevant public excerpts were available."

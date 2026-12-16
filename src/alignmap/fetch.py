"""Fetch alignment-related papers from the public arXiv API.

Design notes
------------
* Standard library only (urllib + ElementTree) - no scraping dependency.
* One query per calendar year, so every year gets the same term set and the same
  per-year cap; results are cached per (term-set, year) as JSONL.
* Polite by default: >= 3 s between requests (arXiv's published guidance),
  exponential back-off on HTTP 429 / 5xx, descriptive User-Agent.
* Network access is injectable (``http_get``), which is how the tests run offline.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from .corpus import write_jsonl

ARXIV_API = "https://export.arxiv.org/api/query"
NS = {
    "a": "http://www.w3.org/2005/Atom",
    "os": "http://a9.com/-/spec/opensearch/1.1/",
    "ax": "http://arxiv.org/schemas/atom",
}

DEFAULT_CATEGORIES = ["cs.AI", "cs.LG", "cs.CL", "cs.CY", "stat.ML"]

# Phrases that already named recognisable subfields by 2022. Keeping the *same* list
# for every year matters: a term that only exists after 2023 would make a subfield look
# "emerging" purely because of how the corpus was queried.
CORE_TERMS = [
    "AI alignment",
    "AI safety",
    "value alignment",
    "scalable oversight",
    "reward hacking",
    "specification gaming",
    "mechanistic interpretability",
    "reinforcement learning from human feedback",
    "corrigibility",
    "goal misgeneralization",
    "inner alignment",
    "deceptive alignment",
    "AI existential risk",
]

# Adds vocabulary that is (mostly) post-2022. Useful for coverage, but see above.
EXTENDED_TERMS = CORE_TERMS + [
    "weak-to-strong generalization",
    "alignment faking",
    "emergent misalignment",
    "AI scheming",
    "AI control",
    "chain-of-thought monitorability",
    "sycophancy",
    "constitutional AI",
    "model organisms of misalignment",
    "automated alignment research",
]

# A broader list that keeps the rule of CORE_TERMS: every phrase here was already in use for an
# alignment or AI-safety topic before 2023, so no year is favoured by vocabulary that did not exist yet.
# It exists because the core list finds very few papers in 2021-2022 (keyword search misses work whose
# authors used other names for the same problems). Some of these phrases became much more common after
# 2022 (e.g. "red teaming"); that is growth in use, which is what the analysis measures, not new
# vocabulary.
BROAD_TERMS = CORE_TERMS + [
    "value learning",
    "reward modeling",
    "learning from human preferences",
    "reward tampering",
    "reward misspecification",
    "mesa-optimization",
    "objective robustness",
    "power-seeking",
    "instrumental convergence",
    "safe exploration",
    "negative side effects",
    "AI safety via debate",
    "iterated amplification",
    "eliciting latent knowledge",
    "truthful AI",
    "red teaming",
    "cooperative AI",
    "assistance games",
    "machine ethics",
    "AGI safety",
    "AI risk",
    "superintelligence",
    "AI governance",
]

TERM_SETS = {"core": CORE_TERMS, "broad": BROAD_TERMS, "extended": EXTENDED_TERMS}

HttpGet = Callable[[str], str]


def terms_tag(terms: Sequence[str]) -> str:
    for name, listed in TERM_SETS.items():
        if list(terms) == listed:
            return name
    return "custom-" + hashlib.sha1("|".join(terms).encode()).hexdigest()[:8]


def build_query(
    terms: Sequence[str],
    start: date,
    end: date,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
) -> str:
    term_q = " OR ".join(f'all:"{t}"' for t in terms)
    cat_q = " OR ".join(f"cat:{c}" for c in categories)
    return (
        f"({term_q}) AND ({cat_q}) AND "
        f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
    )


def _url(query: str, start: int, n: int) -> str:
    params = {
        "search_query": query,
        "start": start,
        "max_results": n,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    return ARXIV_API + "?" + urllib.parse.urlencode(params)


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def parse_feed(xml_text: str) -> tuple[list[dict], int]:
    """Parse an arXiv Atom response into (records, totalResults)."""
    root = ET.fromstring(xml_text)
    total = int(root.findtext("os:totalResults", default="0", namespaces=NS) or 0)
    records: list[dict] = []
    for entry in root.findall("a:entry", NS):
        id_url = (entry.findtext("a:id", default="", namespaces=NS) or "").strip()
        if "/api/errors" in id_url or "/abs/" not in id_url:
            continue  # arXiv reports API errors as a pseudo-entry
        arxiv_id = re.sub(r"v\d+$", "", id_url.split("/abs/", 1)[1])
        primary = entry.find("ax:primary_category", NS)
        records.append(
            {
                "id": f"arxiv:{arxiv_id}",
                "source": "arxiv",
                "title": _clean(entry.findtext("a:title", default="", namespaces=NS)),
                "authors": [
                    _clean(a.findtext("a:name", default="", namespaces=NS))
                    for a in entry.findall("a:author", NS)
                ],
                "text": _clean(entry.findtext("a:summary", default="", namespaces=NS)),
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "date_published": _clean(entry.findtext("a:published", default="", namespaces=NS)),
                "categories": [c.get("term") for c in entry.findall("a:category", NS)],
                "primary_category": primary.get("term") if primary is not None else None,
            }
        )
    return records, total


# arXiv has enforced tighter per-IP limits since February 2026 and a throttle (HTTP 429) can last
# several minutes, so the waits grow to five minutes (about 27 minutes in all) before giving up.
RETRY_WAITS = (30, 60, 120, 240, 300, 300, 300, 300)
# Server errors (5xx) and network failures get a shorter schedule: when arXiv keeps failing on a
# request, the caller asks for a smaller page instead of waiting it out (see fetch_window).
SERVER_ERROR_WAITS = (30, 60, 120)
MAX_RETRY_AFTER = 900  # never wait longer than this, whatever the server asks
MIN_PAGE_SIZE = 25


def _retry_after(exc) -> float:
    """Seconds the server asked us to wait (Retry-After header), or 0."""
    headers = getattr(exc, "headers", None) or {}
    try:
        return min(MAX_RETRY_AFTER, max(0.0, float(headers.get("Retry-After"))))
    except (TypeError, ValueError):
        return 0.0


def default_http_get(
    url: str, *, waits: Sequence[float] = RETRY_WAITS, server_waits: Sequence[float] = SERVER_ERROR_WAITS,
    timeout: int = 60, sleep=time.sleep, log=print,
) -> str:
    """GET with retries: ``waits`` for throttling (429), ``server_waits`` for 5xx and network errors.

    Each kind of failure has its own budget; the last failure of a kind is raised.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "alignmap/0.1 (research prototype)"})
    used = {"throttle": 0, "server": 0}
    while True:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            code = getattr(exc, "code", None)
            if code == 429:
                kind, schedule = "throttle", waits
            elif code is None or code >= 500:
                kind, schedule = "server", server_waits
            else:
                raise
            if used[kind] == len(schedule):
                raise
            wait = max(schedule[used[kind]], _retry_after(exc))
            used[kind] += 1
            log(f"    arXiv answered {code or type(exc).__name__}; waiting {wait:.0f} s "
                f"(retry {used[kind]} of {len(schedule)})")
            sleep(wait)


def fetch_window(
    query: str,
    *,
    max_results: int = 3000,
    page_size: int = 100,
    delay: float = 3.1,
    http_get: HttpGet | None = None,
    sleep=time.sleep,
    log=print,
    info: dict | None = None,
    empty_retries: int = 3,
) -> list[dict]:
    """Page through one arXiv query, returning at most ``max_results`` records.

    arXiv sometimes answers a valid page with no entries. Such a page is asked for again
    (``empty_retries`` times, after a longer pause); if it stays empty the query stops early, a warning
    is logged and ``info`` (if given) records ``stopped_early`` and the total arXiv reported.
    """
    http_get = http_get or functools.partial(default_http_get, sleep=sleep, log=log)
    out: list[dict] = []
    start, total, empty = 0, 0, 0
    stopped_early = False
    while len(out) < max_results:
        n = min(page_size, max_results - len(out))
        try:
            records, total = parse_feed(http_get(_url(query, start, n)))
        except urllib.error.HTTPError as exc:
            # arXiv tends to fail on heavy requests: ask for the same papers in smaller pages
            if exc.code >= 500 and n > MIN_PAGE_SIZE:
                page_size = max(MIN_PAGE_SIZE, n // 2)
                log(f"    arXiv keeps failing on {n} papers per request; trying {page_size}")
                sleep(delay)
                continue
            raise
        if not records and start < min(total, max_results):
            if empty < empty_retries:
                empty += 1
                log(f"    empty page at {start} of {total}; asking again in {10 * delay:.0f} s")
                sleep(10 * delay)
                continue
            stopped_early = True
            log(f"    WARNING: arXiv kept returning empty pages; stopped at {start} of {total}")
            break
        empty = 0
        out.extend(records)
        start += len(records)
        log(f"    {len(out)}/{min(total, max_results)}")
        if not records or start >= total:
            break
        sleep(delay)
    if info is not None:
        info.update(total_reported=total, stopped_early=stopped_early, page_size_used=page_size)
    return out


def fetch_years(
    years: Sequence[int],
    out_dir,
    terms: Sequence[str],
    *,
    max_per_year: int = 3000,
    refresh: bool = False,
    page_size: int = 100,
    delay: float = 3.1,
    terms_per_query: int | None = None,
    http_get: HttpGet | None = None,
    sleep=time.sleep,
    log=print,
) -> list[Path]:
    """Fetch (or reuse cached) per-year JSONL files; returns their paths.

    The current calendar year is always re-fetched because it is still growing.
    A manifest with the exact query terms and retrieval time is written next to the data.
    ``terms_per_query`` splits the OR over the terms into several lighter queries whose results are
    merged without duplicates (the union is the same set of papers); a year's file is written only
    once all its queries have succeeded.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = terms_tag(terms)
    manifest_path = out_dir / f"manifest_{tag}.json"
    manifest = {"tag": tag, "terms": list(terms), "categories": DEFAULT_CATEGORIES, "years": {}}
    if manifest_path.exists():
        try:
            manifest["years"] = json.loads(manifest_path.read_text(encoding="utf-8")).get("years", {})
        except json.JSONDecodeError:
            pass

    this_year = date.today().year
    paths: list[Path] = []
    for y in years:
        path = out_dir / f"arxiv_{tag}_{y}.jsonl"
        if path.exists() and not refresh and y < this_year:
            log(f"{y}: cached ({path.name})")
            paths.append(path)
            continue
        log(f"{y}: fetching from arXiv ...")
        k = terms_per_query or len(terms)
        chunks = [list(terms[i:i + k]) for i in range(0, len(terms), k)]
        merged: dict[str, dict] = {}
        infos: list[dict] = []
        for j, chunk in enumerate(chunks, 1):
            if len(chunks) > 1:
                log(f"  query {j} of {len(chunks)} ({len(chunk)} terms)")
            info: dict = {}
            found = fetch_window(
                build_query(chunk, date(y, 1, 1), date(y, 12, 31)),
                max_results=max_per_year,
                page_size=page_size,
                delay=delay,
                http_get=http_get,
                sleep=sleep,
                log=log,
                info=info,
            )
            for rec in found:
                merged.setdefault(rec["id"], rec)
            infos.append({**info, "n": len(found), "capped": len(found) >= max_per_year})
            if j < len(chunks):
                sleep(delay)
        records = list(merged.values())
        write_jsonl(records, path)
        manifest["years"][str(y)] = {
            "n": len(records),
            "capped": any(i["capped"] for i in infos),
            "total_reported": sum(i.get("total_reported") or 0 for i in infos),
            "stopped_early": any(i.get("stopped_early", False) for i in infos),
            "queries": len(chunks),
            "terms_per_query": k,
            "per_query": [{key: i.get(key) for key in ("n", "total_reported", "page_size_used")} for i in infos],
            "retrieved": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        # saved after every year, so an interrupted fetch keeps the provenance of the years it finished
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        paths.append(path)
        sleep(delay)

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return paths

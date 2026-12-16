"""arXiv fetching, tested offline against hand-written Atom responses."""

import urllib.parse
from datetime import date

import pytest

from alignmap import fetch
from alignmap.corpus import read_jsonl

ENTRY = """
  <entry>
    <id>http://arxiv.org/abs/{aid}v2</id>
    <updated>2023-01-01T00:00:00Z</updated>
    <published>{published}</published>
    <title>{title}</title>
    <summary>  {summary}
    </summary>
    <author><name>Ada Example</name></author>
    <author><name>Grace Sample</name></author>
    <arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="cs.CY" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CY" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
  </entry>"""


def make_feed(entries: list[str], total: int) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        f"<opensearch:totalResults>{total}</opensearch:totalResults>"
        + "".join(entries)
        + "</feed>"
    )


def entry(i: int, **kw) -> str:
    return ENTRY.format(
        aid=kw.get("aid", f"2301.{i:05d}"),
        published=kw.get("published", "2023-01-11T17:59:13Z"),
        title=kw.get("title", f"Paper {i}"),
        summary=kw.get("summary", f"Abstract {i}."),
    )


def test_parse_feed_extracts_fields():
    xml = make_feed(
        [entry(1, aid="2301.04567", title="Scaling Reward\n   Models:  An Empirical Study")],
        total=1,
    )
    records, total = fetch.parse_feed(xml)
    assert total == 1
    (rec,) = records
    assert rec["id"] == "arxiv:2301.04567"  # version suffix stripped
    assert rec["title"] == "Scaling Reward Models: An Empirical Study"
    assert rec["text"] == "Abstract 1."
    assert rec["authors"] == ["Ada Example", "Grace Sample"]
    assert rec["url"] == "https://arxiv.org/abs/2301.04567"
    assert rec["date_published"] == "2023-01-11T17:59:13Z"
    assert rec["categories"] == ["cs.CY", "cs.AI"]
    assert rec["primary_category"] == "cs.CY"
    assert rec["source"] == "arxiv"


def test_parse_feed_handles_old_style_ids():
    records, _ = fetch.parse_feed(make_feed([entry(1, aid="hep-th/9901001")], total=1))
    assert records[0]["id"] == "arxiv:hep-th/9901001"


def test_parse_feed_skips_api_error_entries():
    error = (
        "<entry><id>http://arxiv.org/api/errors#incorrect_id_format_for_1234</id>"
        "<title>Error</title><summary>bad request</summary></entry>"
    )
    records, _ = fetch.parse_feed(make_feed([error], total=1))
    assert records == []


def test_build_query_has_phrases_categories_and_dates():
    q = fetch.build_query(["AI alignment", "reward hacking"], date(2022, 1, 1), date(2022, 12, 31))
    assert 'all:"AI alignment" OR all:"reward hacking"' in q
    assert "cat:cs.AI" in q and "cat:stat.ML" in q
    assert "submittedDate:[202201010000 TO 202212312359]" in q


def test_terms_tag_distinguishes_term_sets():
    assert fetch.terms_tag(fetch.CORE_TERMS) == "core"
    assert fetch.terms_tag(fetch.EXTENDED_TERMS) == "extended"
    assert fetch.terms_tag(["a"]).startswith("custom-")
    assert fetch.terms_tag(["a"]) != fetch.terms_tag(["b"])


def fake_arxiv(total: int, calls: list):
    """An http_get that serves `total` fake papers, honouring start / max_results."""

    def http_get(url: str) -> str:
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        start, n = int(qs["start"][0]), int(qs["max_results"][0])
        calls.append((start, n))
        return make_feed([entry(i) for i in range(start, min(start + n, total))], total)

    return http_get


def test_fetch_window_paginates_and_sleeps_between_pages():
    calls, sleeps = [], []
    out = fetch.fetch_window(
        "q", max_results=100, page_size=2, delay=3.1,
        http_get=fake_arxiv(5, calls), sleep=sleeps.append, log=lambda *_: None,
    )
    assert len(out) == 5
    assert calls == [(0, 2), (2, 2), (4, 2)]
    assert sleeps == [3.1, 3.1]  # between pages, not after the last one


def test_fetch_window_respects_max_results():
    calls = []
    out = fetch.fetch_window(
        "q", max_results=3, page_size=2,
        http_get=fake_arxiv(50, calls), sleep=lambda s: None, log=lambda *_: None,
    )
    assert len(out) == 3
    assert calls == [(0, 2), (2, 1)]


def test_fetch_years_writes_manifest_and_reuses_cache(tmp_path):
    calls = []
    kwargs = dict(
        terms=["AI alignment"], max_per_year=10, page_size=5,
        http_get=fake_arxiv(4, calls), sleep=lambda s: None, log=lambda *_: None,
    )
    paths = fetch.fetch_years([2022], tmp_path, **kwargs)
    assert len(read_jsonl(paths[0])) == 4
    n_calls = len(calls)
    assert n_calls > 0
    assert (tmp_path / f"manifest_{fetch.terms_tag(['AI alignment'])}.json").exists()

    fetch.fetch_years([2022], tmp_path, **kwargs)  # past year + cache present -> no new requests
    assert len(calls) == n_calls

    fetch.fetch_years([2022], tmp_path, refresh=True, **kwargs)
    assert len(calls) > n_calls


def test_http_get_retries_then_gives_up(monkeypatch):
    import urllib.error

    attempts, waits = [], []

    def boom(req, timeout=None):
        attempts.append(1)
        raise urllib.error.HTTPError(req.full_url, 503, "unavailable", {}, None)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", boom)
    with pytest.raises(urllib.error.HTTPError):
        fetch.default_http_get("http://x", server_waits=(5, 10), sleep=waits.append, log=lambda *_: None)
    assert len(attempts) == 3
    assert waits == [5, 10]  # one wait per retry, no sleep after the final failure


def test_default_waits_ride_out_a_throttle_of_several_minutes():
    assert fetch.RETRY_WAITS[0] >= 30 and max(fetch.RETRY_WAITS) >= 300
    assert sum(fetch.RETRY_WAITS) >= 20 * 60  # arXiv's per-IP throttle can last minutes, not seconds


def test_http_get_waits_out_a_429_and_honours_retry_after(monkeypatch):
    import urllib.error

    answers = iter([
        urllib.error.HTTPError("http://x", 429, "Rate exceeded", {"Retry-After": "200"}, None),
        urllib.error.HTTPError("http://x", 429, "Rate exceeded", {}, None),
    ])

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"ok"

    def flaky(req, timeout=None):
        exc = next(answers, None)
        if exc is not None:
            raise exc
        return Resp()

    monkeypatch.setattr(fetch.urllib.request, "urlopen", flaky)
    waits, logs = [], []
    assert fetch.default_http_get("http://x", waits=(30, 60), sleep=waits.append, log=logs.append) == "ok"
    assert waits == [200, 60]  # the server's Retry-After wins when it asks for longer
    assert len(logs) == 2 and "429" in logs[0] and "200 s" in logs[0]


def test_an_empty_page_is_asked_for_again_before_moving_on():
    calls, sleeps = [], []
    real = fake_arxiv(5, calls)
    hiccups = {2: 1}  # the page starting at 2 comes back empty once

    def http_get(url):
        start = int(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["start"][0])
        if hiccups.get(start):
            hiccups[start] -= 1
            calls.append(("empty", start))
            return make_feed([], 5)
        return real(url)

    info = {}
    out = fetch.fetch_window("q", page_size=2, delay=1.0, http_get=http_get, sleep=sleeps.append,
                             log=lambda *_: None, info=info)
    assert len(out) == 5 and info["total_reported"] == 5 and info["stopped_early"] is False
    assert ("empty", 2) in calls and 10.0 in sleeps


def test_persistently_empty_pages_stop_the_query_and_say_so(tmp_path):
    def http_get(url):
        start = int(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["start"][0])
        return make_feed([entry(i) for i in range(start, start + 2)] if start < 2 else [], 6)

    logs = []
    paths = fetch.fetch_years([2022], tmp_path, ["AI alignment"], page_size=2, http_get=http_get,
                              sleep=lambda s: None, log=logs.append)
    assert len(read_jsonl(paths[0])) == 2
    manifest = next(tmp_path.glob("manifest_*.json")).read_text(encoding="utf-8")
    assert '"stopped_early": true' in manifest and '"total_reported": 6' in manifest
    assert any("WARNING" in line for line in logs)


def test_finished_years_are_in_the_manifest_even_if_a_later_year_fails(tmp_path):
    calls = []
    good = fake_arxiv(3, calls)

    def http_get(url):
        if "2023" in urllib.parse.unquote(url):
            raise RuntimeError("throttled for good")
        return good(url)

    with pytest.raises(RuntimeError):
        fetch.fetch_years([2022, 2023], tmp_path, ["AI alignment"], page_size=5, http_get=http_get,
                          sleep=lambda s: None, log=lambda *_: None)
    manifest = next(tmp_path.glob("manifest_*.json")).read_text(encoding="utf-8")
    assert '"2022"' in manifest and '"2023"' not in manifest
    # and a rerun starts at the year that failed
    calls.clear()
    fetch.fetch_years([2022], tmp_path, ["AI alignment"], page_size=5, http_get=good,
                      sleep=lambda s: None, log=lambda *_: None)
    assert calls == []


def test_cli_fetch_passes_the_page_size(monkeypatch, tmp_path):
    from alignmap import cli

    seen = {}
    monkeypatch.setattr(cli, "fetch_years", lambda years, out, terms, **kw: seen.update(kw) or [])
    assert cli.main(["fetch", "--years", "2022-2022", "--page-size", "500", "--delay", "5",
                     "--out", str(tmp_path)]) == 0
    assert seen["page_size"] == 500 and seen["delay"] == 5


def test_http_get_does_not_retry_client_errors(monkeypatch):
    import urllib.error

    attempts = []

    def not_found(req, timeout=None):
        attempts.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "nope", {}, None)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", not_found)
    with pytest.raises(urllib.error.HTTPError):
        fetch.default_http_get("http://x", sleep=lambda s: None, log=lambda *_: None)
    assert len(attempts) == 1


def test_broad_terms_extend_the_core_list_with_pre_2023_phrases_only():
    from alignmap.fetch import BROAD_TERMS, CORE_TERMS, EXTENDED_TERMS, TERM_SETS, terms_tag

    assert BROAD_TERMS[: len(CORE_TERMS)] == CORE_TERMS and len(BROAD_TERMS) > len(CORE_TERMS)
    post_2022 = set(EXTENDED_TERMS) - set(CORE_TERMS)
    assert not post_2022 & set(BROAD_TERMS)  # none of the post-2022 vocabulary
    assert len(set(BROAD_TERMS)) == len(BROAD_TERMS)
    assert terms_tag(BROAD_TERMS) == "broad" and set(TERM_SETS) == {"core", "broad", "extended"}


def test_cli_accepts_the_broad_term_set():
    from alignmap.cli import build_parser

    assert build_parser().parse_args(["fetch", "--terms", "broad"]).terms == "broad"


def test_throttling_and_server_errors_have_separate_budgets(monkeypatch):
    import urllib.error

    answers = iter([429, 500, 429, 500])

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"ok"

    def flaky(req, timeout=None):
        code = next(answers, None)
        if code is not None:
            raise urllib.error.HTTPError("http://x", code, "err", {}, None)
        return Resp()

    monkeypatch.setattr(fetch.urllib.request, "urlopen", flaky)
    waits = []
    out = fetch.default_http_get("http://x", waits=(300, 300), server_waits=(30, 60), sleep=waits.append,
                                 log=lambda *_: None)
    assert out == "ok" and waits == [300, 30, 300, 60]


def test_server_errors_are_not_waited_out_for_long():
    assert sum(fetch.SERVER_ERROR_WAITS) <= 5 * 60 < sum(fetch.RETRY_WAITS)


def test_a_failing_heavy_page_is_asked_for_in_smaller_pages():
    import urllib.error

    calls, logs = [], []
    serve = fake_arxiv(120, calls)

    def http_get(url):
        n = int(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["max_results"][0])
        if n > 50:
            calls.append(("fail", n))
            raise urllib.error.HTTPError(url, 500, "Internal Server Error", {}, None)
        return serve(url)

    info = {}
    out = fetch.fetch_window("q", page_size=200, delay=1.0, http_get=http_get, sleep=lambda s: None,
                             log=logs.append, info=info)
    assert len(out) == 120 and len({r["id"] for r in out}) == 120
    assert ("fail", 200) in calls and ("fail", 100) in calls and info["page_size_used"] == 50
    assert any("trying 100" in line for line in logs)


def test_a_server_error_at_the_smallest_page_size_is_raised():
    import urllib.error

    def http_get(url):
        raise urllib.error.HTTPError(url, 500, "Internal Server Error", {}, None)

    with pytest.raises(urllib.error.HTTPError):
        fetch.fetch_window("q", page_size=100, http_get=http_get, sleep=lambda s: None, log=lambda *_: None)


def test_a_client_error_is_not_retried_with_smaller_pages():
    import urllib.error

    calls = []

    def http_get(url):
        calls.append(url)
        raise urllib.error.HTTPError(url, 400, "Bad Request", {}, None)

    with pytest.raises(urllib.error.HTTPError):
        fetch.fetch_window("q", page_size=100, http_get=http_get, sleep=lambda s: None, log=lambda *_: None)
    assert len(calls) == 1


def _by_term_arxiv(papers_by_term: dict, queries: list):
    """An http_get that answers an OR query with the union of the papers of the terms it contains."""
    def http_get(url):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        q, start, n = qs["search_query"][0], int(qs["start"][0]), int(qs["max_results"][0])
        queries.append(q)
        ids = sorted({i for term, found in papers_by_term.items() if f'all:"{term}"' in q for i in found})
        return make_feed([entry(i) for i in ids[start:start + n]], len(ids))
    return http_get


def test_split_queries_give_the_same_papers_as_one_query(tmp_path):
    papers = {"a": [1, 2, 3], "b": [3, 4], "c": [5], "d": [1, 6]}
    one, split = [], []
    p1 = fetch.fetch_years([2022], tmp_path / "one", list(papers), http_get=_by_term_arxiv(papers, one),
                           sleep=lambda s: None, log=lambda *_: None)
    p2 = fetch.fetch_years([2022], tmp_path / "split", list(papers), terms_per_query=2,
                           http_get=_by_term_arxiv(papers, split), sleep=lambda s: None, log=lambda *_: None)
    ids = lambda p: sorted(r["id"] for r in read_jsonl(p[0]))  # noqa: E731
    assert ids(p1) == ids(p2) and len(ids(p2)) == 6  # paper 1 and paper 3 are found twice, kept once
    assert len(one) == 1 and len(split) == 2
    manifest = next((tmp_path / "split").glob("manifest_*.json")).read_text(encoding="utf-8")
    assert '"queries": 2' in manifest and '"terms_per_query": 2' in manifest


def test_a_year_is_saved_only_when_all_its_queries_succeed(tmp_path):
    papers = {"a": [1, 2], "b": [3]}
    good = _by_term_arxiv(papers, [])

    def http_get(url):
        if 'all:"b"' in urllib.parse.unquote_plus(url):
            raise RuntimeError("arXiv down")
        return good(url)

    with pytest.raises(RuntimeError):
        fetch.fetch_years([2022], tmp_path, list(papers), terms_per_query=1, http_get=http_get,
                          sleep=lambda s: None, log=lambda *_: None)
    assert not list(tmp_path.glob("arxiv_*_2022.jsonl"))


def test_cli_fetch_passes_terms_per_query(monkeypatch, tmp_path):
    from alignmap import cli

    seen = {}
    monkeypatch.setattr(cli, "fetch_years", lambda years, out, terms, **kw: seen.update(kw) or [])
    assert cli.main(["fetch", "--years", "2022-2022", "--terms-per-query", "12", "--out", str(tmp_path)]) == 0
    assert seen["terms_per_query"] == 12

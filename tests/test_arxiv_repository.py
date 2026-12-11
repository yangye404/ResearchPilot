"""arXiv repository 的解析、检索与错误处理测试（全部离线）。"""

from __future__ import annotations

import httpx
import pytest

from researchpilot.errors import (
    PaperSourceParseError,
    PaperSourceUnavailableError,
)
from researchpilot.repositories import (
    SUPPORTED_SOURCES,
    ArxivRepository,
    build_arxiv_query,
    build_repository,
    parse_atom,
)
from researchpilot.repositories.mock import MockPaperRepository

FEED_HEADER = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<feed xmlns="http://www.w3.org/2005/Atom" '
    'xmlns:arxiv="http://arxiv.org/schemas/atom">'
    "<title>ArXiv Query Results</title>"
)


def _entry(
    *,
    arxiv_id: str = "2401.01234v2",
    title: str = "Deep Learning for Smoke Detection",
    summary: str = "We propose a CNN for early smoke detection.",
    published: str = "2024-01-03T18:00:00Z",
    authors: tuple[str, ...] = ("Alice Chen", "Bob Li"),
    categories: tuple[str, ...] = ("cs.CV", "cs.AI"),
    primary: str | None = "cs.CV",
    doi: str | None = "10.1234/mock.doi",
    with_pdf: bool = True,
    with_alternate: bool = True,
) -> str:
    author_xml = "".join(f"<author><name>{name}</name></author>" for name in authors)
    category_xml = "".join(f'<category term="{term}"/>' for term in categories)
    primary_xml = (
        f'<arxiv:primary_category term="{primary}" scheme="http://arxiv.org/schemas/atom"/>'
        if primary
        else ""
    )
    doi_xml = f"<arxiv:doi>{doi}</arxiv:doi>" if doi else ""
    alternate = (
        f'<link href="https://arxiv.org/abs/{arxiv_id}" rel="alternate" type="text/html"/>'
        if with_alternate
        else ""
    )
    pdf = (
        f'<link title="pdf" href="https://arxiv.org/pdf/{arxiv_id}" '
        'rel="related" type="application/pdf"/>'
        if with_pdf
        else ""
    )
    return (
        "<entry>"
        f"<id>http://arxiv.org/abs/{arxiv_id}</id>"
        f"<published>{published}</published>"
        f"<updated>{published}</updated>"
        f"<title>{title}</title>"
        f"<summary>{summary}</summary>"
        f"{author_xml}{primary_xml}{category_xml}{doi_xml}{alternate}{pdf}"
        "</entry>"
    )


def _feed(*entries: str) -> str:
    return FEED_HEADER + "".join(entries) + "</feed>"


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _repo(client: httpx.Client, **kwargs) -> ArxivRepository:
    kwargs.setdefault("min_interval_s", 0.0)
    kwargs.setdefault("sleep", lambda _seconds: None)
    return ArxivRepository(client=client, **kwargs)


class TestParsing:
    def test_parses_complete_entry(self):
        papers, errors = parse_atom(_feed(_entry()))
        assert errors == []
        paper = papers[0]
        assert paper.paper_id == "2401.01234"
        assert paper.title == "Deep Learning for Smoke Detection"
        assert paper.abstract.startswith("We propose a CNN")
        assert paper.authors == ["Alice Chen", "Bob Li"]
        assert paper.year == 2024
        assert paper.published_date == "2024-01-03"
        assert paper.source == "arxiv"
        assert paper.is_simulated is False
        assert paper.source_url == "https://arxiv.org/abs/2401.01234v2"
        assert paper.pdf_url == "https://arxiv.org/pdf/2401.01234v2"
        assert paper.doi == "10.1234/mock.doi"

    def test_parses_multiple_entries(self):
        feed = _feed(_entry(arxiv_id="2401.00001v1"), _entry(arxiv_id="2402.00002v3"))
        papers, errors = parse_atom(feed)
        assert errors == []
        assert [paper.paper_id for paper in papers] == ["2401.00001", "2402.00002"]

    def test_author_list_is_preserved(self):
        papers, _ = parse_atom(_feed(_entry(authors=("A", "B", "C", "D"))))
        assert papers[0].authors == ["A", "B", "C", "D"]

    def test_categories_are_deduplicated_and_primary_first(self):
        papers, _ = parse_atom(
            _feed(_entry(categories=("cs.AI", "cs.CV", "cs.AI"), primary="cs.CV"))
        )
        assert papers[0].categories == ["cs.CV", "cs.AI"]

    def test_missing_optional_fields_are_tolerated(self):
        papers, errors = parse_atom(
            _feed(_entry(doi=None, with_pdf=False, categories=(), primary=None))
        )
        assert errors == []
        paper = papers[0]
        assert paper.doi is None
        assert paper.pdf_url is None
        assert paper.categories == []
        assert paper.source_url == "https://arxiv.org/abs/2401.01234v2"

    def test_malformed_entry_is_reported_but_others_survive(self):
        broken = "<entry><title>No id</title></entry>"
        papers, errors = parse_atom(_feed(_entry(), broken))
        assert len(papers) == 1
        assert len(errors) == 1
        assert "entry 解析失败" in errors[0]

    def test_empty_feed_returns_no_papers(self):
        assert parse_atom(_feed()) == ([], [])

    def test_malformed_xml_raises_parse_error(self):
        with pytest.raises(PaperSourceParseError):
            parse_atom("<feed><entry>")

    def test_empty_body_raises_parse_error(self):
        with pytest.raises(PaperSourceParseError):
            parse_atom("   ")

    def test_non_feed_root_raises_parse_error(self):
        with pytest.raises(PaperSourceParseError):
            parse_atom("<html><body>maintenance</body></html>")


class TestQueryBuilding:
    def test_builds_or_query_with_quotes(self):
        query = build_arxiv_query(["smoke detection", "deep learning"])
        assert query == 'all:"smoke detection" OR all:"deep learning"'

    def test_strips_quotes_to_avoid_query_injection(self):
        query = build_arxiv_query(['smoke" OR all:"everything'])
        assert query.count('all:"') == 1
        assert "everything" in query

    def test_empty_queries_produce_empty_string(self):
        assert build_arxiv_query(["  "]) == ""


class TestSearchBehaviour:
    def test_search_returns_papers_and_metadata(self):
        client = _client(lambda request: httpx.Response(200, text=_feed(_entry())))
        outcome = _repo(client).search_detailed(["smoke detection"], year_from=2024, year_to=2026)
        assert outcome.status == "ok"
        assert outcome.source == "arxiv"
        assert len(outcome.papers) == 1
        assert outcome.papers[0].paper_id == "2401.01234"

    def test_search_filters_by_year(self):
        client = _client(
            lambda request: httpx.Response(
                200,
                text=_feed(
                    _entry(arxiv_id="2401.00001v1", published="2024-01-03T00:00:00Z"),
                    _entry(arxiv_id="1901.00002v1", published="2019-01-03T00:00:00Z"),
                ),
            )
        )
        outcome = _repo(client).search_detailed(["smoke detection"], year_from=2024, year_to=2026)
        assert [paper.paper_id for paper in outcome.papers] == ["2401.00001"]

    def test_search_respects_limit(self):
        entries = [
            _entry(
                arxiv_id=f"2401.0000{i}v1",
                title=f"Deep Learning for Smoke Detection {i}",
            )
            for i in range(1, 6)
        ]
        client = _client(lambda request: httpx.Response(200, text=_feed(*entries)))
        outcome = _repo(client).search_detailed(
            ["smoke detection"], year_from=2024, year_to=2026, limit=2
        )
        assert len(outcome.papers) == 2

    def test_search_deduplicates_same_paper_versions(self):
        feed = _feed(
            _entry(arxiv_id="2401.00001v1"),
            _entry(arxiv_id="2401.00001v3"),
        )
        client = _client(lambda request: httpx.Response(200, text=feed))
        outcome = _repo(client).search_detailed(["smoke detection"], year_from=2024, year_to=2026)
        assert [paper.paper_id for paper in outcome.papers] == ["2401.00001"]

    def test_search_returns_empty_status_for_no_results(self):
        client = _client(lambda request: httpx.Response(200, text=_feed()))
        outcome = _repo(client).search_detailed(["smoke detection"], year_from=2024, year_to=2026)
        assert outcome.status == "empty"
        assert outcome.papers == []

    def test_partial_status_keeps_parsed_results(self):
        broken = "<entry><title>No id</title></entry>"
        client = _client(lambda request: httpx.Response(200, text=_feed(_entry(), broken)))
        outcome = _repo(client).search_detailed(["smoke detection"], year_from=2024, year_to=2026)
        assert outcome.status == "partial"
        assert len(outcome.papers) == 1
        assert outcome.errors

    def test_search_sends_normalized_limited_query(self):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, text=_feed(_entry()))

        queries = [f"smoke detection variant {i}" for i in range(8)]
        _repo(_client(handler)).search_detailed(queries, year_from=2024, year_to=2026)
        search_query = captured[0].url.params["search_query"]
        assert search_query.count('all:"') <= 4
        assert captured[0].url.params["max_results"] == "20"

    def test_extra_queries_do_not_increase_request_count(self):
        calls: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(200, text=_feed(_entry()))

        _repo(_client(handler)).search_detailed(
            ["smoke detection", "deep learning", "wildfire"], year_from=2024, year_to=2026
        )
        assert len(calls) == 1


class TestErrorHandling:
    def test_server_error_retries_then_raises(self):
        calls: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(503, text="busy")

        repo = _repo(_client(handler), max_retries=2)
        with pytest.raises(PaperSourceUnavailableError):
            repo.search_detailed(["smoke"], year_from=2024, year_to=2026)
        assert len(calls) == 3
        assert repo.request_count == 3

    def test_timeout_retries_then_raises(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            raise httpx.ConnectTimeout("timed out", request=request)

        repo = _repo(_client(handler), max_retries=1)
        with pytest.raises(PaperSourceUnavailableError):
            repo.search_detailed(["smoke"], year_from=2024, year_to=2026)
        assert calls["n"] == 2

    def test_client_error_is_not_retried(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(400, text="invalid query")

        repo = _repo(_client(handler), max_retries=3)
        with pytest.raises(PaperSourceUnavailableError):
            repo.search_detailed(["smoke"], year_from=2024, year_to=2026)
        assert calls["n"] == 1

    def test_parse_failure_raises_instead_of_returning_empty(self):
        client = _client(lambda request: httpx.Response(200, text="<html>maintenance</html>"))
        with pytest.raises(PaperSourceParseError):
            _repo(client).search_detailed(["smoke"], year_from=2024, year_to=2026)

    def test_simple_search_propagates_failure(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="down")

        repo = _repo(_client(handler), max_retries=0)
        with pytest.raises(PaperSourceUnavailableError):
            repo.search(["smoke"], year_from=2024, year_to=2026)

    def test_requests_are_throttled(self):
        sleeps: list[float] = []
        client = _client(lambda request: httpx.Response(200, text=_feed(_entry())))
        repo = ArxivRepository(
            client=client,
            min_interval_s=3.0,
            sleep=sleeps.append,
            monotonic=lambda: 100.0,
        )
        repo.search_detailed(["smoke"], year_from=2024, year_to=2026)
        assert sleeps == []
        repo.search_detailed(["smoke"], year_from=2024, year_to=2026)
        assert sleeps == [3.0]

    def test_rate_limit_honours_retry_after_header(self):
        sleeps: list[float] = []
        client = _client(
            lambda request: httpx.Response(429, text="slow down", headers={"Retry-After": "7"})
        )
        repo = ArxivRepository(
            client=client,
            max_retries=1,
            min_interval_s=0.0,
            sleep=sleeps.append,
            monotonic=lambda: 100.0,
        )
        with pytest.raises(PaperSourceUnavailableError):
            repo.search_detailed(["smoke"], year_from=2024, year_to=2026)
        assert sleeps == [7.0]

    def test_rate_limit_without_header_uses_longer_backoff(self):
        sleeps: list[float] = []
        client = _client(lambda request: httpx.Response(429, text="slow down"))
        repo = ArxivRepository(
            client=client,
            max_retries=1,
            min_interval_s=0.0,
            sleep=sleeps.append,
            monotonic=lambda: 100.0,
        )
        with pytest.raises(PaperSourceUnavailableError):
            repo.search_detailed(["smoke"], year_from=2024, year_to=2026)
        assert sleeps == [5.0]


class TestFactoryAndOwnership:
    def test_factory_builds_mock(self):
        assert isinstance(build_repository("mock"), MockPaperRepository)

    def test_factory_builds_arxiv(self):
        repo = build_repository("arxiv")
        try:
            assert isinstance(repo, ArxivRepository)
            assert repo.source == "arxiv"
        finally:
            repo.close()

    def test_factory_rejects_unknown_source(self):
        with pytest.raises(ValueError):
            build_repository("semantic-scholar")
        assert set(SUPPORTED_SOURCES) == {"mock", "arxiv"}

    def test_injected_client_is_not_closed_by_repository(self):
        client = _client(lambda request: httpx.Response(200, text=_feed()))
        repo = _repo(client)
        repo.close()
        assert client.is_closed is False
        client.close()

    def test_owned_client_is_closed(self):
        repo = ArxivRepository()
        repo.close()
        assert repo._client.is_closed is True

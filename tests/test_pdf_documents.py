"""PDF 获取、解析与证据定位的离线测试。"""

from __future__ import annotations

from pathlib import Path

import httpx
import pymupdf
import pytest

from researchpilot.documents import (
    FullTextService,
    PdfFetcher,
    PdfFetchError,
    build_evidence_ref,
    normalize_whitespace,
    parse_pdf,
    quote_matches,
)
from researchpilot.schemas import Paper

PAGE_ONE = (
    "Journal of Mock Studies 2024\n"
    "Abstract\n"
    "We study early smoke detection with a lightweight network.\n"
    "1 Introduction\n"
    "Smoke detection matters for fire safety and is widely studied in prior work.\n"
    "2 Method\n"
    "We combine MobileNetV3 with a temporal attention module for smoke detection."
)

PAGE_TWO = (
    "Journal of Mock Studies 2024\n"
    "3 Experiments\n"
    "We evaluate on SmokeBench and report 94.2 percent accuracy on the test split.\n"
    "4 Conclusion\n"
    "The method is lightweight and works in real time on a single GPU."
)


def make_pdf(path: Path, pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=10)
    data = document.tobytes()
    document.close()
    path.write_bytes(data)
    return data


def paper(pdf_url: str | None = "https://example.test/paper.pdf") -> Paper:
    return Paper(
        paper_id="ft-1",
        title="Deep Learning for Smoke Detection",
        year=2024,
        abstract="We study smoke detection.",
        source_url="https://example.test/abs/ft-1",
        pdf_url=pdf_url,
    )


def _fetcher(tmp_path: Path, handler, **kwargs) -> PdfFetcher:
    kwargs.setdefault("max_retries", 0)
    return PdfFetcher(
        cache_dir=tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


class TestParsing:
    def test_extracts_paragraphs_with_pages_and_ids(self, tmp_path):
        path = tmp_path / "paper.pdf"
        make_pdf(path, [PAGE_ONE, PAGE_TWO])
        document = parse_pdf(path, paper_id="ft-1", title="T")

        assert document.status == "parsed"
        assert document.page_count == 2
        assert [p.paragraph_id for p in document.paragraphs] == [
            "p0001",
            "p0002",
            "p0003",
            "p0004",
            "p0005",
        ]
        assert [p.page_start for p in document.paragraphs] == [1, 1, 1, 2, 2]
        assert document.paragraphs[0].page_end == 1

    def test_detects_sections(self, tmp_path):
        path = tmp_path / "paper.pdf"
        make_pdf(path, [PAGE_ONE, PAGE_TWO])
        document = parse_pdf(path, paper_id="ft-1")
        assert [p.section for p in document.paragraphs] == [
            "abstract",
            "introduction",
            "method",
            "experiments",
            "conclusion",
        ]

    def test_detects_roman_numeral_section_headings(self):
        from researchpilot.documents.parser import detect_section

        assert detect_section("I. INTRODUCTION") == "introduction"
        assert detect_section("II. RELATED WORK") == "related_work"
        assert detect_section("III. PROPOSED METHOD") == "method"
        assert detect_section("III. SPATIO-TEMPORAL CROSS NETWORKS") == "method"
        assert detect_section("IV. EXPERIMENTS") == "experiments"
        assert detect_section("V. CONCLUSION") == "conclusion"

    def test_unknown_section_is_not_fabricated(self, tmp_path):
        path = tmp_path / "paper.pdf"
        make_pdf(path, ["Some body text without any heading, long enough to be kept."])
        document = parse_pdf(path, paper_id="ft-1")
        assert document.status == "parsed"
        assert document.paragraphs[0].section == "unknown"

    def test_inline_abstract_keeps_body_text_with_section(self, tmp_path):
        path = tmp_path / "paper.pdf"
        make_pdf(
            path,
            [
                "Abstract: We study smoke detection with a temporal model and report "
                "results on a public benchmark."
            ],
        )
        document = parse_pdf(path, paper_id="ft-1")
        assert document.status == "parsed"
        assert document.paragraphs[0].section == "abstract"
        assert document.paragraphs[0].text.startswith("We study")
        assert "Abstract" not in document.paragraphs[0].text

    def test_repeated_header_is_removed(self, tmp_path):
        path = tmp_path / "paper.pdf"
        make_pdf(path, [PAGE_ONE, PAGE_TWO])
        document = parse_pdf(path, paper_id="ft-1")
        assert all("Journal of Mock Studies" not in p.text for p in document.paragraphs)

    def test_empty_pdf_reports_scanned_like_status(self, tmp_path):
        path = tmp_path / "empty.pdf"
        document = pymupdf.open()
        document.new_page()
        document.save(path)
        document.close()

        parsed = parse_pdf(path, paper_id="ft-1")
        assert parsed.status == "empty_text"
        assert "OCR" in (parsed.message or "")

    def test_corrupt_pdf_is_parse_failed(self, tmp_path):
        path = tmp_path / "broken.pdf"
        path.write_bytes(b"%PDF-1.4\nthis is not really a pdf")
        parsed = parse_pdf(path, paper_id="ft-1")
        assert parsed.status == "parse_failed"
        assert parsed.message

    def test_recorded_parser_version(self, tmp_path):
        path = tmp_path / "paper.pdf"
        make_pdf(path, [PAGE_ONE])
        parsed = parse_pdf(path, paper_id="ft-1")
        assert parsed.parser == "pymupdf"
        assert parsed.parser_version


class TestFetching:
    def test_downloads_and_caches(self, tmp_path):
        path = tmp_path / "served.pdf"
        payload = make_pdf(path, [PAGE_ONE])
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(200, content=payload)

        fetcher = _fetcher(tmp_path / "cache", handler)
        first = fetcher.fetch(paper())
        second = fetcher.fetch(paper())

        assert first.from_cache is False
        assert second.from_cache is True
        assert calls["n"] == 1
        assert first.path.read_bytes()[:5] == b"%PDF-"

    def test_non_pdf_response_is_rejected(self, tmp_path):
        fetcher = _fetcher(
            tmp_path / "cache", lambda request: httpx.Response(200, content=b"<html>nope</html>")
        )
        with pytest.raises(PdfFetchError) as excinfo:
            fetcher.fetch(paper())
        assert excinfo.value.category == "not_pdf"

    def test_size_limit_is_enforced(self, tmp_path):
        oversized = b"%PDF-1.4\n" + b"0" * 5000
        fetcher = _fetcher(
            tmp_path / "cache",
            lambda request: httpx.Response(200, content=oversized),
            max_bytes=1024,
        )
        with pytest.raises(PdfFetchError) as excinfo:
            fetcher.fetch(paper())
        assert excinfo.value.category == "too_large"

    def test_timeout_is_retried_then_reported(self, tmp_path):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            raise httpx.ConnectTimeout("slow", request=request)

        fetcher = _fetcher(tmp_path / "cache", handler, max_retries=1)
        with pytest.raises(PdfFetchError) as excinfo:
            fetcher.fetch(paper())
        assert excinfo.value.category == "timeout"
        assert calls["n"] == 2

    def test_http_error_is_reported(self, tmp_path):
        fetcher = _fetcher(
            tmp_path / "cache",
            lambda request: httpx.Response(404, text="missing"),
            max_retries=3,
        )
        with pytest.raises(PdfFetchError) as excinfo:
            fetcher.fetch(paper())
        assert excinfo.value.category == "http_error"

    def test_missing_pdf_url_is_reported(self, tmp_path):
        fetcher = _fetcher(tmp_path / "cache", lambda request: httpx.Response(200))
        with pytest.raises(PdfFetchError) as excinfo:
            fetcher.fetch(paper(pdf_url=None))
        assert excinfo.value.category == "no_pdf_url"

    def test_invalid_cache_file_is_replaced(self, tmp_path):
        cache = tmp_path / "cache"
        cache.mkdir()
        (cache / "ft-1.pdf").write_bytes(b"not a pdf")
        payload = make_pdf(tmp_path / "served.pdf", [PAGE_ONE])
        fetcher = _fetcher(cache, lambda request: httpx.Response(200, content=payload))
        result = fetcher.fetch(paper())
        assert result.from_cache is False
        assert result.path.read_bytes()[:5] == b"%PDF-"


class TestService:
    def test_download_failure_keeps_metadata_and_continues(self, tmp_path):
        payload = make_pdf(tmp_path / "served.pdf", [PAGE_ONE])

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("bad.pdf"):
                return httpx.Response(500, text="boom")
            return httpx.Response(200, content=payload)

        service = FullTextService(_fetcher(tmp_path / "cache", handler), max_papers=5)
        good = paper()
        bad = Paper(
            paper_id="ft-2",
            title="Broken",
            year=2024,
            source_url="https://example.test/abs/ft-2",
            pdf_url="https://example.test/bad.pdf",
        )
        documents = service.prepare([good, bad])

        assert documents["ft-1"].status == "parsed"
        assert documents["ft-2"].status == "download_failed"
        assert documents["ft-2"].pdf_url == "https://example.test/bad.pdf"

    def test_papers_without_pdf_are_not_requested(self, tmp_path):
        service = FullTextService(_fetcher(tmp_path / "cache", lambda request: httpx.Response(200)))
        documents = service.prepare([paper(pdf_url=None)])
        assert documents["ft-1"].status == "not_available"

    def test_max_papers_limit(self, tmp_path):
        payload = make_pdf(tmp_path / "served.pdf", [PAGE_ONE])
        service = FullTextService(
            _fetcher(tmp_path / "cache", lambda request: httpx.Response(200, content=payload)),
            max_papers=1,
        )
        papers = [
            Paper(
                paper_id=f"p{i}",
                title=f"Paper {i}",
                year=2024,
                pdf_url="https://example.test/p.pdf",
            )
            for i in range(2)
        ]
        documents = service.prepare(papers)
        assert documents["p0"].status == "parsed"
        assert documents["p1"].status == "not_requested"

    def test_search_prefers_relevant_section(self, tmp_path):
        payload = make_pdf(tmp_path / "served.pdf", [PAGE_ONE, PAGE_TWO])
        service = FullTextService(
            _fetcher(tmp_path / "cache", lambda request: httpx.Response(200, content=payload))
        )
        service.prepare([paper()])
        hits = service.search("ft-1", "smoke detection method", limit=2)
        assert hits
        assert any(hit.section in {"abstract", "method"} for hit in hits)

    def test_summary_contains_page_and_paragraph_counts(self, tmp_path):
        payload = make_pdf(tmp_path / "served.pdf", [PAGE_ONE, PAGE_TWO])
        service = FullTextService(
            _fetcher(tmp_path / "cache", lambda request: httpx.Response(200, content=payload))
        )
        service.prepare([paper()])
        summary = service.summary()["ft-1"]
        assert summary["status"] == "parsed"
        assert summary["page_count"] == 2
        assert summary["paragraph_count"] == 5
        assert service.stats()["parsed"] == 1
        assert service.stats()["pages"] == 2


class TestEvidence:
    def test_quote_matches_is_whitespace_insensitive(self):
        assert quote_matches("smoke   detection", "We study smoke detection here.")

    def test_quote_matches_supports_ellipsis(self):
        assert quote_matches("We study ... here.", "We study smoke detection here.")

    def test_quote_mismatch_is_detected(self):
        assert not quote_matches("We invented this result", "We study smoke detection.")

    def test_empty_quote_never_matches(self):
        assert not quote_matches("", "any text")
        assert not quote_matches(None, "any text")

    def test_build_evidence_ref_is_verbatim(self, tmp_path):
        path = tmp_path / "paper.pdf"
        make_pdf(path, [PAGE_ONE])
        document = parse_pdf(
            path,
            paper_id="ft-1",
            title="T",
            source_url="https://example.test/abs",
            pdf_url="https://example.test/paper.pdf",
        )
        paragraph = document.paragraphs[2]
        ref = build_evidence_ref(document, paragraph)

        assert ref.source_type == "fulltext"
        assert ref.paragraph_id == paragraph.paragraph_id
        assert ref.section == "method"
        assert ref.page_start == 1
        assert normalize_whitespace(ref.quote or "") in normalize_whitespace(paragraph.text)
        assert ref.anchor() == f"ft-1#{paragraph.paragraph_id}"

    def test_service_evidence_for_returns_refs(self, tmp_path):
        payload = make_pdf(tmp_path / "served.pdf", [PAGE_ONE])
        service = FullTextService(
            _fetcher(tmp_path / "cache", lambda request: httpx.Response(200, content=payload))
        )
        service.prepare([paper()])
        refs = service.evidence_for("ft-1", "smoke detection", limit=2)
        assert refs
        assert all(ref.paragraph_id for ref in refs)

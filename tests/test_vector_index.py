"""FAISS 索引构建、检索与持久化测试（全部离线）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from researchpilot.embeddings import HashingEmbedding
from researchpilot.schemas import FullTextDocument, PaperParagraph
from researchpilot.snapshots import CorpusSnapshot
from researchpilot.vector_index import (
    IndexMismatchError,
    ParagraphIndex,
    VectorIndexError,
)


def paragraph(
    paper_id: str,
    paragraph_id: str,
    text: str,
    *,
    section: str = "unknown",
    page: int = 1,
) -> PaperParagraph:
    return PaperParagraph(
        paper_id=paper_id,
        paragraph_id=paragraph_id,
        section=section,
        page_start=page,
        page_end=page,
        text=text,
    )


CORPUS = [
    paragraph(
        "p1",
        "p0001",
        "We use a temporal attention module for smoke detection.",
        section="method",
        page=2,
    ),
    paragraph(
        "p1",
        "p0002",
        "Experiments compare accuracy on a wildfire benchmark.",
        section="experiments",
        page=4,
    ),
    paragraph(
        "p2",
        "p0001",
        "A lightweight network detects smoke in surveillance video.",
        section="abstract",
        page=1,
    ),
]


def build_index(storage: Path | None = None, **kwargs) -> ParagraphIndex:
    embedding = HashingEmbedding(dimension=32)
    index = ParagraphIndex(embedding, storage_dir=storage, **kwargs)
    index.sync(CORPUS)
    return index


class TestBuildAndSearch:
    def test_build_reports_embedded_count(self):
        embedding = HashingEmbedding(dimension=32)
        index = ParagraphIndex(embedding)
        assert index.sync(CORPUS) == 3
        assert index.count == 3

    def test_ranking_puts_relevant_paragraph_first(self):
        index = build_index()
        hits = index.search("smoke detection", top_k=2)
        assert hits
        assert hits[0].paragraph.paper_id == "p1"
        assert hits[0].paragraph.paragraph_id == "p0001"
        assert hits[0].rank == 1
        assert hits[0].score >= hits[-1].score

    def test_hit_maps_back_to_full_paragraph_metadata(self):
        index = build_index()
        hit = index.search("temporal attention", top_k=1)[0]
        assert hit.paragraph.paper_id == "p1"
        assert hit.paragraph.paragraph_id == "p0001"
        assert hit.paragraph.section == "method"
        assert hit.paragraph.page_start == 2
        assert "temporal attention" in hit.paragraph.text

    def test_cross_paper_search(self):
        index = build_index()
        papers = {hit.paragraph.paper_id for hit in index.search("smoke", top_k=3)}
        assert papers == {"p1", "p2"}

    def test_filter_by_paper_id(self):
        index = build_index()
        hits = index.search("smoke", top_k=3, paper_ids=["p2"])
        assert hits
        assert all(hit.paragraph.paper_id == "p2" for hit in hits)

    def test_filter_by_section(self):
        index = build_index()
        hits = index.search("smoke", top_k=3, sections=["experiments"])
        assert hits
        assert all(hit.paragraph.section == "experiments" for hit in hits)

    def test_empty_index_returns_empty(self):
        index = ParagraphIndex(HashingEmbedding(dimension=32))
        assert index.search("smoke", top_k=3) == []

    def test_empty_query_returns_empty(self):
        index = build_index()
        assert index.search("   ", top_k=3) == []

    def test_top_k_limit(self):
        index = build_index()
        assert len(index.search("smoke network accuracy", top_k=1)) == 1

    def test_ties_use_same_order_with_equivalent_filtered_scope(self):
        index = ParagraphIndex(HashingEmbedding(32))
        index.sync([paragraph("p1", f"p{i:04d}", "smoke detection") for i in range(20)])
        scoped = index.search("smoke detection", top_k=3, paper_ids=["p1"])
        whole = index.search("smoke detection", top_k=3)
        assert [hit.paragraph.paragraph_id for hit in scoped] == ["p0000", "p0001", "p0002"]
        assert whole == scoped


class TestSyncBehaviour:
    def test_unchanged_paragraphs_are_reused(self):
        index = build_index()
        assert index.sync(CORPUS) == 0
        assert index.count == 3

    def test_duplicate_keys_are_collapsed(self):
        index = ParagraphIndex(HashingEmbedding(dimension=32))
        duplicate = paragraph("p1", "p0001", "duplicate text for the same key")
        index.sync([CORPUS[0], duplicate])
        assert index.count == 1

    def test_rebuild_removes_stale_paragraphs(self):
        index = build_index()
        index.sync([CORPUS[0]])
        assert index.count == 1
        hits = index.search("wildfire benchmark", top_k=3)
        assert all(hit.paragraph.paragraph_id == "p0001" for hit in hits)

    def test_changed_text_is_reembedded(self):
        index = build_index()
        changed = paragraph("p1", "p0001", "completely different wording about lidar")
        assert index.sync([changed]) == 1
        assert index.search("lidar", top_k=1)[0].paragraph.text.startswith("completely")


class TestPersistence:
    def test_save_and_reload(self, tmp_path):
        index = build_index(tmp_path / "idx")
        index.save()
        loaded = ParagraphIndex.load(tmp_path / "idx", HashingEmbedding(dimension=32))
        assert loaded.count == 3
        hits = loaded.search("smoke detection", top_k=1)
        assert hits[0].paragraph.paragraph_id == "p0001"
        assert hits[0].paragraph.section == "method"
        assert hits[0].paragraph.page_start == 2

    def test_manifest_records_model_and_dimension(self, tmp_path):
        build_index(tmp_path / "idx").save()
        manifest = json.loads((tmp_path / "idx" / "manifest.json").read_text("utf-8"))
        assert manifest["model_name"] == "hashing-32"
        assert manifest["dimension"] == 32
        assert manifest["index_version"] == 1
        assert manifest["count"] == 3

    def test_dimension_mismatch_is_rejected(self, tmp_path):
        build_index(tmp_path / "idx").save()
        with pytest.raises(IndexMismatchError):
            ParagraphIndex.load(tmp_path / "idx", HashingEmbedding(dimension=64))

    def test_model_mismatch_is_rejected(self, tmp_path):
        build_index(tmp_path / "idx").save()

        class _Other(HashingEmbedding):
            @property
            def name(self) -> str:
                return "other-model"

        with pytest.raises(IndexMismatchError):
            ParagraphIndex.load(tmp_path / "idx", _Other(dimension=32))

    def test_index_version_mismatch_is_rejected(self, tmp_path):
        build_index(tmp_path / "idx").save()
        path = tmp_path / "idx" / "manifest.json"
        manifest = json.loads(path.read_text("utf-8"))
        manifest["index_version"] = 99
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(IndexMismatchError):
            ParagraphIndex.load(tmp_path / "idx", HashingEmbedding(dimension=32))

    def test_count_mismatch_is_rejected(self, tmp_path):
        build_index(tmp_path / "idx").save()
        path = tmp_path / "idx" / "manifest.json"
        manifest = json.loads(path.read_text("utf-8"))
        manifest["count"] = 99
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(VectorIndexError):
            ParagraphIndex.load(tmp_path / "idx", HashingEmbedding(dimension=32))

    def test_missing_manifest_is_rejected(self, tmp_path):
        with pytest.raises(VectorIndexError):
            ParagraphIndex.load(tmp_path / "nope", HashingEmbedding(dimension=32))

    def test_vectors_are_persisted(self, tmp_path):
        build_index(tmp_path / "idx").save()
        matrix = np.load(tmp_path / "idx" / "vectors.npy")
        assert matrix.shape == (3, 32)
        assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)


def snapshot(*paragraphs: PaperParagraph) -> CorpusSnapshot:
    return CorpusSnapshot.from_documents(
        FullTextDocument(
            paper_id=paper_id,
            status="parsed",
            parser_version="fixture",
            page_count=max(p.page_end for p in paragraphs if p.paper_id == paper_id),
            paragraphs=[p for p in paragraphs if p.paper_id == paper_id],
        )
        for paper_id in dict.fromkeys(p.paper_id for p in paragraphs)
    )


class TestSnapshotPersistence:
    def test_reuses_only_matching_snapshot_and_model(self, tmp_path):
        corpus = snapshot(*CORPUS)
        index = ParagraphIndex(HashingEmbedding(32), storage_dir=tmp_path)
        assert index.sync_snapshot(corpus) == 3
        assert ParagraphIndex.has_snapshot_cache(tmp_path)

        restored = ParagraphIndex(HashingEmbedding(32), storage_dir=tmp_path)
        assert restored.sync_snapshot(corpus) == 0
        assert restored.search("smoke detection") == index.search("smoke detection")

        other_model = ParagraphIndex(HashingEmbedding(64), storage_dir=tmp_path)
        assert other_model.sync_snapshot(corpus) == 3
        assert len(list((tmp_path / "snapshots" / corpus.snapshot_id).glob("*.npz"))) == 2

    def test_changed_page_and_section_reuse_vector_but_publish_new_snapshot(self, tmp_path):
        original = snapshot(CORPUS[0])
        changed_paragraph = CORPUS[0].model_copy(
            update={"page_start": 6, "page_end": 7, "section": "results"}
        )
        revised = snapshot(changed_paragraph)
        assert original.snapshot_id != revised.snapshot_id
        index = ParagraphIndex(HashingEmbedding(32), storage_dir=tmp_path)
        assert index.sync_snapshot(original) == 1
        assert index.sync_snapshot(revised) == 0
        assert (
            index.search("temporal attention")[0].paragraph.model_dump()
            == changed_paragraph.model_dump()
        )

        restored = ParagraphIndex(HashingEmbedding(32), storage_dir=tmp_path)
        assert restored.sync_snapshot(original) == 0
        assert restored.search("temporal attention")[0].paragraph.page_start == 2
        assert restored.sync_snapshot(revised) == 0
        assert restored.search("temporal attention")[0].paragraph.page_start == 6

    def test_corrupt_same_shape_vectors_are_rebuilt(self, tmp_path):
        corpus = snapshot(*CORPUS)
        initial = ParagraphIndex(HashingEmbedding(32), storage_dir=tmp_path)
        assert initial.sync_snapshot(corpus) == 3
        (cache_file,) = (tmp_path / "snapshots" / corpus.snapshot_id).glob("*.npz")
        with np.load(cache_file, allow_pickle=False) as artifact:
            vectors = artifact["vectors"]
            metadata = artifact["metadata"]
        np.savez(cache_file, metadata=metadata, vectors=np.roll(vectors, 1, axis=0))

        rebuilt = ParagraphIndex(HashingEmbedding(32), storage_dir=tmp_path)
        assert rebuilt.sync_snapshot(corpus) == 3
        assert rebuilt.search("smoke detection") == initial.search("smoke detection")
        assert rebuilt.sync_snapshot(corpus) == 0
        assert rebuilt.sync_snapshot(corpus, force=True) == 3

    def test_empty_snapshot_does_not_load_embedding_model(self, tmp_path):
        class UnavailableEmbedding(HashingEmbedding):
            @property
            def dimension(self) -> int:
                pytest.fail("empty snapshot must not resolve an embedding dimension")

        index = ParagraphIndex(UnavailableEmbedding(32), storage_dir=tmp_path)
        assert index.sync_snapshot(snapshot()) == 0
        assert index.search("smoke detection") == []
        assert not ParagraphIndex.has_snapshot_cache(tmp_path)

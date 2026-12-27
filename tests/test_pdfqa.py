"""Fast tests. Small stand-ins replace the AI models, so nothing is downloaded."""
import io
from pathlib import Path

import numpy as np
import pytest

from pdfqa.answer import build_messages, cited_pages, write_answer
from pdfqa.documents import DocumentError, Passage, read_pdf, split_text
from pdfqa.search import KeywordIndex, SemanticIndex, important_words

SAMPLE = Path(__file__).parent.parent / "sample" / "library_handbook.pdf"
PASSAGES = [
    Passage(1, "Cats sleep most of the day"),
    Passage(2, "Refunds are paid within ten days"),
    Passage(3, "Parking is free on Sunday"),
]


class TopicEmbedder:
    """Knows three topics, so 'kitten' lands next to 'cats'."""

    topics = [{"cats", "kitten"}, {"refunds", "money"}, {"parking", "car"}]

    def encode(self, texts, normalize_embeddings, show_progress_bar):
        assert normalize_embeddings
        vectors = np.array([
            [0.01 + len(topic & set(text.lower().split())) for topic in self.topics] for text in texts
        ])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_sample_pdf_keeps_page_numbers():
    assert [p.page for p in read_pdf(SAMPLE)] == list(range(1, 9))


def test_uploaded_bytes_are_accepted():
    assert len(read_pdf(io.BytesIO(SAMPLE.read_bytes()))) == 8


def test_bad_file_gives_a_clear_error():
    with pytest.raises(DocumentError):
        read_pdf(io.BytesIO(b"this is not a pdf"))


def test_chunks_overlap_and_keep_every_word():
    words = [str(n) for n in range(230)]
    parts = split_text(" ".join(words), page=4)
    assert parts[0].text.split()[-25:] == parts[1].text.split()[:25]
    assert {w for p in parts for w in p.text.split()} == set(words)
    assert {p.page for p in parts} == {4}


def test_semantic_search_returns_the_closest_passage():
    score, passage = SemanticIndex(PASSAGES, TopicEmbedder()).search("my kitten")[0]
    assert passage.page == 1
    assert score == pytest.approx(1, abs=0.01)


def test_semantic_search_handles_fewer_passages_than_requested():
    assert len(SemanticIndex(PASSAGES[:1], TopicEmbedder()).search("car", top=3)) == 1


def test_keyword_search_matches_plurals_and_rejects_unknown_topics():
    index = KeywordIndex(PASSAGES)
    assert index.search("When is my refund paid?")[0][1].page == 2
    assert index.search("quantum chemistry") == []


def test_stopwords_are_removed():
    assert important_words("What is the refund?") == ["refund"]


def test_answer_uses_sources_and_question():
    seen = {}

    def writer(messages, **options):
        seen.update(messages=messages, options=options)
        return [{"generated_text": messages + [{"role": "assistant", "content": " Ten days. "}]}]

    results = [(0.9, PASSAGES[1]), (0.2, PASSAGES[0])]
    assert write_answer("How long do refunds take?", results, writer) == "Ten days."
    assert "[Page 2] Refunds are paid" in seen["messages"][1]["content"]
    assert seen["options"]["do_sample"] is False
    assert cited_pages(results) == [1, 2]


def test_no_results_never_calls_the_model():
    assert "could not find" in write_answer("Anything?", [], writer=None)
    assert build_messages("Q", [])[0]["role"] == "system"

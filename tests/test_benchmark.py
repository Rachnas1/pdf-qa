"""Checks on the scoring itself, with answers worked out by hand."""
from benchmark import find_ranks, flatten, interval, summarize
from pdfqa.documents import Passage
from pdfqa.search import HybridIndex, KeywordIndex

CATS, REFUNDS, PARKING = (
    Passage(1, "Cats sleep most of the day"),
    Passage(2, "Refunds are paid within ten days"),
    Passage(3, "Parking is free on Sunday"),
)


class FixedIndex:
    def __init__(self, *order):
        self.order = order

    def search(self, question, top=3):
        return [(1.0, passage) for passage in self.order[:top]]


def test_scores_match_hand_calculation():
    assert summarize([1, 2, None, 10]) == {"hit@1": 0.25, "hit@5": 0.5, "mrr@10": 0.4}


def test_ranks_start_at_one_and_misses_are_none():
    index = KeywordIndex([CATS, REFUNDS, PARKING])
    assert find_ranks(index, [("refunds paid", 2), ("refunds paid", 3)]) == [1, None]


def test_interval_has_no_width_when_every_question_is_right():
    assert interval([1] * 50, rounds=100) == [1.0, 1.0]


def test_interval_surrounds_the_score():
    low, high = interval([1, None] * 100, rounds=500)
    assert low < 0.5 < high


def test_questions_point_to_their_own_paragraph():
    squad = {"data": [{"paragraphs": [
        {"context": "A", "qas": [{"question": " a? "}]},
        {"context": "B", "qas": [{"question": "b?"}, {"question": "c?"}]},
    ]}]}
    passages, questions = flatten(squad)
    assert [p.text for p in passages] == ["A", "B"]
    assert questions == [("a?", 1), ("b?", 2), ("c?", 2)]


def test_hybrid_prefers_a_passage_both_methods_found():
    merged = HybridIndex([FixedIndex(CATS, REFUNDS), FixedIndex(PARKING, REFUNDS)])
    assert merged.search("anything")[0][1] == REFUNDS


def test_hybrid_still_works_when_one_method_finds_nothing():
    assert HybridIndex([FixedIndex(), FixedIndex(CATS)]).search("anything")[0][1] == CATS

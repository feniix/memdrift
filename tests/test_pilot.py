"""Seam: the pilot's inputs — known changes come from the confirmed change histories."""

from memdrift.pilot import changes_for

HISTORIES = [{"bank": "b", "observation_id": "h1", "subject": "reranker", "states": [
    {"state": "MiniLM", "document_id": "d1", "date": "2026-10-01"},
    {"state": "hs-rerank-1", "document_id": "d2", "date": "2026-11-03"},
    {"state": "hs-rerank-1 cap 100", "document_id": "d3", "date": "2026-11-18"}]},
    {"bank": "other", "observation_id": "h2", "subject": "x", "states": [
        {"state": "a", "document_id": "d1", "date": "1"}, {"state": "b", "document_id": "d9", "date": "2"}]}]


def test_changes_are_consecutive_states_of_the_banks_histories():
    assert changes_for(HISTORIES, "b") == [
        {"id": "h1:0", "subject": "reranker", "old": "MiniLM", "new": "hs-rerank-1"},
        {"id": "h1:1", "subject": "reranker", "old": "hs-rerank-1", "new": "hs-rerank-1 cap 100"}]


def test_changes_can_be_limited_to_documents_on_either_side():
    assert [c["id"] for c in changes_for(HISTORIES, "b", {"d3"})] == ["h1:1"]

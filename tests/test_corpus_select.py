"""Seam: select_documents(listings, target, seed) -> the corpus documents (DESIGN.md §3)."""

from collections import Counter

from memdrift.corpus import select_documents


def listing(bank: str, n: int, kinds: dict[str, float], length: int = 4000) -> list[dict]:
    """n documents in one bank, kinds in the given proportions."""
    docs, i = [], 0
    for kind, share in kinds.items():
        for _ in range(round(n * share)):
            docs.append({"id": f"{kind}:{bank}-{i}", "created_at": f"2026-10-{1 + i % 28:02d}T10:00:00+00:00",
                         "text_length": length, "memory_unit_count": 3})
            i += 1
    return docs


LISTINGS = {
    "coding-agent::project-b": listing("ek", 1600, {"conversation": 0.8, "survey-baseline": 0.2}),
    "coding-agent::project-a": listing("ep", 900, {"conversation": 0.45, "chat": 0.35, "shaped": 0.12, "survey-baseline": 0.08}),
    "coding-agent::project-c": listing("hl", 60, {"conversation": 0.9, "gitlog": 0.05, "survey-baseline": 0.05})
    + [{"id": "initiative-marker-kp-1-update:x", "created_at": "2026-12-01T00:00:00+00:00", "text_length": 3000, "memory_unit_count": 2},
       {"id": "correction-foo:y", "created_at": "2026-12-01T00:00:00+00:00", "text_length": 3000, "memory_unit_count": 2},
       # As production writes them: no "kind:" prefix.
       {"id": "initiative-marker-kp-6eb6d0c7d8c54fb1ac13caa5c7e719be", "created_at": "2026-12-01T00:00:00+00:00", "text_length": 3000, "memory_unit_count": 2},
       {"id": "correction-production-reranker-is-hs-rerank-1", "created_at": "2026-12-01T00:00:00+00:00", "text_length": 3000, "memory_unit_count": 2},
       {"id": "conversation:tiny", "created_at": "2026-12-01T00:00:00+00:00", "text_length": 200, "memory_unit_count": 1},
       {"id": "conversation:huge", "created_at": "2026-12-01T00:00:00+00:00", "text_length": 500_000, "memory_unit_count": 9},
       {"id": "conversation:nofacts", "created_at": "2026-12-01T00:00:00+00:00", "text_length": 3000, "memory_unit_count": 0}],
    "coding-agent::dotfiles": listing("df", 70, {"conversation": 0.85, "survey-baseline": 0.15}),
    "coding-agent::website": listing("ws", 80, {"conversation": 0.8, "survey-baseline": 0.2}),
}


def test_selects_the_target_from_every_bank():
    chosen = select_documents(LISTINGS, target=100, seed=1)
    assert len(chosen) == 100
    per_bank = Counter(d["bank"] for d in chosen)
    assert set(per_bank) == set(LISTINGS)
    assert min(per_bank.values()) >= 10  # small banks are not drowned by project-b
    assert per_bank["coding-agent::project-b"] > per_bank["coding-agent::dotfiles"]
    assert len({(d["bank"], d["id"]) for d in chosen}) == 100


def test_spreads_across_document_types_within_a_bank():
    chosen = select_documents(LISTINGS, target=100, seed=1)
    ep_kinds = {d["kind"] for d in chosen if d["bank"] == "coding-agent::project-a"}
    assert ep_kinds == {"conversation", "chat", "shaped", "survey-baseline"}


def test_named_documents_are_grouped_not_one_type_each():
    # Survey pages have ids without a "kind:" prefix (repository-component-map, ...). Each must not
    # become its own document type with a guaranteed slot.
    named = [{"id": f"repository-page-{i}", "created_at": "2026-10-01T00:00:00+00:00", "text_length": 5000,
              "memory_unit_count": 4} for i in range(12)]
    named += [{"id": "hindsight-version-compatibility-notes", "created_at": "2026-10-02T00:00:00+00:00",
               "text_length": 5000, "memory_unit_count": 4}]
    listings = {**LISTINGS, "coding-agent::project-b": LISTINGS["coding-agent::project-b"] + named}
    chosen = select_documents(listings, target=100, seed=1)
    ek = [d for d in chosen if d["bank"] == "coding-agent::project-b"]
    kinds = Counter(d["kind"] for d in ek)
    assert set(kinds) <= {"conversation", "survey-baseline", "survey", "note"}
    assert kinds["survey"] <= 2


def test_excludes_meta_documents_and_out_of_range_lengths():
    chosen = select_documents(LISTINGS, target=100, seed=1)
    ids = {d["id"] for d in chosen}
    for bad in ("initiative-marker-kp-1-update:x", "correction-foo:y", "conversation:tiny", "conversation:huge", "conversation:nofacts",
                "initiative-marker-kp-6eb6d0c7d8c54fb1ac13caa5c7e719be", "correction-production-reranker-is-hs-rerank-1"):
        assert bad not in ids


def test_same_seed_same_corpus_different_seed_different_corpus():
    a = select_documents(LISTINGS, target=100, seed=1)
    assert a == select_documents(LISTINGS, target=100, seed=1)
    assert {d["id"] for d in a} != {d["id"] for d in select_documents(LISTINGS, target=100, seed=2)}


def test_always_includes_required_documents():
    # Documents of confirmed change histories must be in the corpus even if not sampled.
    required = [("coding-agent::project-c", "conversation:hl-3"), ("coding-agent::project-b", "conversation:ek-7")]
    chosen = select_documents(LISTINGS, target=100, seed=1, required=required)
    ids = {(d["bank"], d["id"]) for d in chosen}
    assert set(required) <= ids
    assert len(chosen) == 100


def test_required_documents_are_included_even_when_ineligible():
    # A confirmed change history can cite a short document; it still belongs in the corpus.
    required = [("coding-agent::project-c", "conversation:tiny")]
    chosen = select_documents(LISTINGS, target=100, seed=1, required=required)
    assert ("coding-agent::project-c", "conversation:tiny") in {(d["bank"], d["id"]) for d in chosen}


def test_unknown_required_document_fails_loudly():
    import pytest
    with pytest.raises(ValueError):
        select_documents(LISTINGS, target=100, seed=1, required=[("coding-agent::website", "conversation:gone")])


def test_required_documents_do_not_push_a_bank_past_its_quota_needlessly():
    # Many kinds, several required documents of one kind: the bank keeps to its quota.
    docs = [{"id": f"k{k}:{i}", "created_at": "2026-10-01T00:00:00+00:00", "text_length": 4000, "memory_unit_count": 2}
            for k in range(8) for i in range(5)]
    required = [("b", f"k0:{i}") for i in range(5)]
    chosen = select_documents({"b": docs}, target=10, seed=1, required=required)
    assert len(chosen) == 10

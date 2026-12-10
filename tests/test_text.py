"""Evidence quotes and identifier extraction."""

from memdrift import evidence, identifiers

SOURCE = """The adversarial review of ABC-266 (branch refactor/266-cleanup against
a1b2c3d4) found a P2 regression: “advertised ./sync workspace entrypoints removed
createRetryPolicy”. Defaults stay at 10_000 ms; see packages/sync/src/index.ts
and PR #412. Set HINDSIGHT_API_RERANKER_MAX_CANDIDATES to 100 and upgrade to 1.3.1 with gpt-6.1-sol."""


def test_quote_found_tolerates_formatting_only():
    assert evidence.quote_found('advertised ./sync workspace   entrypoints', SOURCE)
    assert evidence.quote_found('"Advertised ./sync workspace entrypoints removed createRetryPolicy"', SOURCE)
    assert evidence.quote_found("found a P2 regression ... Defaults stay at 10_000 ms", SOURCE)


def test_quote_found_ignores_markdown_emphasis_and_code_marks():
    assert evidence.quote_found("We set retain_mission to the commit mission", "We set **`retain_mission`** to the *commit* mission.")
    assert evidence.quote_found("set `retain_mission` to the **commit**", "We set retain_mission to the commit mission.")


def test_quote_rejects_paraphrase_order_and_trivia():
    assert not evidence.quote_found("the review found a P1 regression", SOURCE)
    assert not evidence.quote_found("Defaults stay at 10_000 ms … found a P2 regression", SOURCE)  # wrong order
    assert not evidence.quote_found("the", SOURCE)  # too short to prove anything
    assert not evidence.quote_found("", SOURCE)


def test_extract_identifiers_by_kind():
    found = identifiers.extract(SOURCE)
    flat = identifiers.flat(found)
    assert "ABC-266" in found["ticket"]
    assert "a1b2c3d4" in found["sha"]
    assert "#412" in found["number_ref"]
    assert "HINDSIGHT_API_RERANKER_MAX_CANDIDATES" in found["env"]
    assert "packages/sync/src/index.ts" in flat
    assert "1.3.1" in found["version"]
    assert "gpt-6.1-sol" in flat
    assert "10_000 ms" in flat or "000 ms" not in flat


def test_identifier_recall_is_verbatim():
    ref = {"ABC-266", "#412", "HINDSIGHT_API_RERANKER_MAX_CANDIDATES", "gpt-6.1-sol"}
    texts = ["ABC-266 was reviewed", "the reranker cap env var is set", "model gpt-6.1-sol in PR #4123"]
    # "#412" must not match inside "#4123"; the env var was paraphrased away.
    assert identifiers.recall(ref, texts) == (2, 4)


def test_sha_prefixes_count_either_way():
    full = "a1b2c3d4e0a4b1c2d3e4f5a6b7c8d9e0f1a2b3c4"
    assert identifiers.present(full, ["fixed in a1b2c3d4"])
    assert identifiers.present("a1b2c3d4", [f"commit {full}"])
    assert not identifiers.present("a1b2c3d5", [f"commit {full}"])

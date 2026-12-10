"""Seam: the nugget audit's passage finder and samples (DESIGN.md §4 audit)."""

from collections import Counter

from memdrift.audit import best_excerpt, recall_documents, sample_nuggets

DOC = "\n".join([f"Line {i}: routine chatter about lunch and the weather." for i in range(200)]
                + ["We set HINDSIGHT_API_RERANKER_MAX_CANDIDATES to 100 in docker-compose.yml (commit 7b7f3eb)."]
                + [f"Line {i}: more routine chatter." for i in range(200, 400)])


def test_excerpt_centres_on_the_line_the_nugget_came_from():
    ex = best_excerpt(DOC, "As of 2026-11-18 the reranker cap HINDSIGHT_API_RERANKER_MAX_CANDIDATES is 100 (commit 7b7f3eb).",
                      width=600)
    assert ex["found"] and len(ex["text"]) <= 700
    hl = ex["text"][ex["start"]:ex["end"]]
    assert "7b7f3eb" in hl and "lunch" not in hl


def test_excerpt_says_when_nothing_matches():
    ex = best_excerpt(DOC, "Quantum entanglement governs payroll.", width=600)
    assert not ex["found"]


def refs(bank, n_docs, per_doc, chars):
    return [{"bank": bank, "id": f"conversation:{bank}{d}", "date": "2026-11-01T00:00:00+00:00", "chars": chars,
             "nuggets": [{"id": f"conversation:{bank}{d}#{k}", "text": f"n{k}", "weight": 1 + k % 3,
                          "importance": "vital"} for k in range(per_doc)]} for d in range(n_docs)]


R = refs("a", 10, 40, 50_000) + refs("b", 5, 8, 4_000) + refs("c", 3, 6, 3_000)


def test_nugget_sample_is_proportional_by_bank_and_reproducible():
    s = sample_nuggets(R, n=60, seed=1)
    assert len(s) == 60 and len({x["id"] for x in s}) == 60
    per_bank = Counter(x["id"].split(":")[1][0] for x in s)
    assert per_bank["a"] > per_bank["b"] > 0 and per_bank["c"] > 0  # every bank, roughly by size
    assert [x["id"] for x in sample_nuggets(R, n=60, seed=1)] == [x["id"] for x in s]


def test_recall_documents_are_short_and_spread_over_banks():
    docs = recall_documents(R, n=4, max_chars=10_000, seed=1)
    assert len(docs) == 4 and all(d["chars"] <= 10_000 for d in docs)
    assert {d["bank"] for d in docs} == {"b", "c"}  # bank a has no short documents


def test_transcripts_are_shown_readable_and_the_highlight_is_one_line():
    import json
    from memdrift.audit import readable
    msg = "\n".join([f"Routine line {i} about lunch." for i in range(80)] + ["Set the reranker cap to 100 in commit 7b7f3eb."]
                    + [f"More routine line {i}." for i in range(80)])
    doc = "\n".join(json.dumps({"role": r, "content": c}) for r, c in [("user", "hi"), ("assistant", msg)])
    text = readable(doc)
    assert text.startswith("user: hi\nassistant: Routine line 0")
    ex = best_excerpt(text, "The reranker cap was set to 100 (commit 7b7f3eb).", width=600)
    assert ex["text"][ex["start"]:ex["end"]] == "Set the reranker cap to 100 in commit 7b7f3eb."
    assert readable("plain text\nstays") == "plain text\nstays"


def test_a_very_long_line_gets_a_short_highlight():
    doc = "x " * 5000 + "the reranker cap HINDSIGHT_API_RERANKER_MAX_CANDIDATES is 100 " + "y " * 5000
    ex = best_excerpt(doc, "Reranker cap HINDSIGHT_API_RERANKER_MAX_CANDIDATES is 100.", width=600)
    hl = ex["text"][ex["start"]:ex["end"]]
    assert "HINDSIGHT_API_RERANKER_MAX_CANDIDATES" in hl and len(hl) <= 400


class J:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def call(self, prompt, schema, rubric, label=""):
        self.prompts.append(prompt)
        return {"json": self.answer}


def test_judge_nugget_sees_the_nugget_and_its_passage():
    from memdrift.audit import PRECISION_CHOICES, judge_nugget
    j = J({"verdict": "importance wrong", "reason": "minor detail marked vital"})
    out = judge_nugget({"text": "Cap is 100.", "importance": "vital"}, "We set the cap to 100.", j)
    assert out == {"verdict": "importance wrong", "reason": "minor detail marked vital"}
    assert "Cap is 100." in j.prompts[0] and "We set the cap to 100." in j.prompts[0] and "vital" in j.prompts[0]
    assert set(PRECISION_CHOICES) >= {"correct", "not what the document says"}


def test_judge_missing_lists_items_and_numbers_the_nuggets():
    from memdrift.audit import judge_missing
    j = J({"missing": ["The deploy needs PGPASSWORD unset.", "  "]})
    out = judge_missing("doc text", [{"text": "Cap is 100."}], j)
    assert out == ["The deploy needs PGPASSWORD unset."] and "1. Cap is 100." in j.prompts[0]


def test_judge_sees_the_whole_document_when_it_fits():
    from memdrift.audit import document_context
    assert document_context(DOC, "reranker cap 7b7f3eb", cap=len(DOC)) == DOC


def test_an_oversized_document_is_cut_around_the_matching_line():
    from memdrift.audit import document_context
    out = document_context(DOC, "HINDSIGHT_API_RERANKER_MAX_CANDIDATES is 100 (commit 7b7f3eb)", cap=3_000)
    assert "7b7f3eb" in out and len(out) <= 3_200
    assert out.startswith("[… earlier part of the document left out …]")
    assert out.endswith("[… later part of the document left out …]")

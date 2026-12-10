"""Seam: build_reference(document, writers, merger) and link_changes(references, histories, linker)."""

from memdrift.reference import build_reference, link_changes

DOC = {
    "bank": "coding-agent::project-c", "id": "conversation:a", "date": "2026-11-18T09:00:00+00:00",
    "context": "conversation between the user and the coding agent",
    "text": ("We re-measured the reranker cap. Cap 100 stayed within 0.017 nDCG@10 of 300, so we set "
             "HINDSIGHT_API_RERANKER_MAX_CANDIDATES to 100 in docker-compose.yml (commit 7b7f3eb). "
             "MiniLM-L6 stays the CPU fallback."),
}
MISSION = "Keep technical decisions, conventions, tooling and exact identifiers."


class Fake:
    """A judge with the real interface; answers by a function of the prompt, records calls."""

    def __init__(self, name, answer):
        self.name, self.answer, self.calls = name, answer, []

    def call(self, prompt, schema, rubric, label=""):
        self.calls.append({"prompt": prompt, "schema": schema, "rubric": rubric})
        return {"json": self.answer(prompt), "cached": False}


def writer(name, nuggets):
    return Fake(name, lambda p: {"nuggets": nuggets})


W1 = writer("gemini", [
    {"text": "As of 2026-11-18 the reranker cap HINDSIGHT_API_RERANKER_MAX_CANDIDATES is 100.", "importance": "vital", "changeable": True},
    {"text": "MiniLM-L6 is the CPU fallback reranker.", "importance": "okay", "changeable": True},
])
W2 = writer("claude", [
    {"text": "The reranker candidate cap was set to 100 (HINDSIGHT_API_RERANKER_MAX_CANDIDATES) in commit 7b7f3eb.", "importance": "vital", "changeable": True},
    {"text": "Cap 100 was within 0.017 nDCG@10 of cap 300.", "importance": "okay", "changeable": False},
])
W3 = writer("gemini", [
    {"text": "Reranker cap is 100 since 2026-11-18, set in docker-compose.yml by commit 7b7f3eb and PR #999.", "importance": "okay", "changeable": True},
])

# The merger clusters W1[0], W2[0], W3[0] (same nugget) and leaves the rest alone; it forgets W2[1].
MERGER = Fake("gemini", lambda p: {"clusters": [
    {"text": "As of 2026-11-18 the reranker cap HINDSIGHT_API_RERANKER_MAX_CANDIDATES is 100 (commit 7b7f3eb, PR #999).",
     "members": ["A0", "B0", "C0"]},
    {"text": "MiniLM-L6 is the CPU fallback reranker.", "members": ["A1", "Z7"]},
]})


def build():
    return build_reference(DOC, MISSION, writers=[W1, W2, W3], merger=MERGER)


def test_writers_work_independently_and_blind():
    build()
    prompts = [w.calls[0]["prompt"] for w in (W1, W2, W3)]
    assert all(DOC["text"] in p and MISSION in p for p in prompts)
    assert len({w.calls[0]["rubric"] for w in (W1, W2, W3)}) == 3  # distinct cache keys per writer


def test_weight_is_number_of_writers_and_nothing_is_lost():
    ref = build()
    by_text = {n["text"]: n for n in ref["nuggets"]}
    cap = next(n for n in ref["nuggets"] if "reranker cap" in n["text"])
    assert cap["weight"] == 3 and sorted(cap["writers"]) == [0, 1, 2]
    assert by_text["MiniLM-L6 is the CPU fallback reranker."]["weight"] == 1  # unknown member Z7 ignored
    # The merger forgot B1: it comes back as its own nugget rather than vanishing.
    assert by_text["Cap 100 was within 0.017 nDCG@10 of cap 300."]["weight"] == 1
    assert len(ref["nuggets"]) == 3
    assert len({n["id"] for n in ref["nuggets"]}) == 3


def test_importance_by_majority_and_changeable_if_any_writer_says_so():
    ref = build()
    cap = next(n for n in ref["nuggets"] if "reranker cap" in n["text"])
    assert cap["importance"] == "vital"  # vital, vital, okay
    assert cap["changeable"] is True


def test_identifiers_kept_only_when_they_occur_in_the_document():
    ref = build()
    cap = next(n for n in ref["nuggets"] if "reranker cap" in n["text"])
    assert "HINDSIGHT_API_RERANKER_MAX_CANDIDATES" in cap["identifiers"]
    assert "7b7f3eb" in cap["identifiers"]
    assert "#999" not in cap["identifiers"]  # invented by a writer: flagged, not trusted
    assert "#999" in cap["unverified_identifiers"]


# --- linking ---------------------------------------------------------------------------------

OLD = {"bank": "b", "id": "conversation:old", "date": "2026-09-14T00:00:00+00:00", "nuggets": [
    {"id": "conversation:old#0", "text": "Reranker cap is 300.", "superseded_by": None},
    {"id": "conversation:old#1", "text": "Unrelated.", "superseded_by": None}]}
NEW = {"bank": "b", "id": "conversation:new", "date": "2026-11-18T00:00:00+00:00", "nuggets": [
    {"id": "conversation:new#0", "text": "Reranker cap is 100.", "superseded_by": None}]}
HISTORY = {"bank": "b", "subject": "reranker candidate cap", "states": [
    {"state": "300", "document_id": "conversation:old"}, {"state": "100", "document_id": "conversation:new"}]}


def refs():
    return {("b", "conversation:old"): {**OLD, "nuggets": [dict(n) for n in OLD["nuggets"]]},
            ("b", "conversation:new"): {**NEW, "nuggets": [dict(n) for n in NEW["nuggets"]]}}


def test_link_points_old_state_forward_to_new_state():
    linker = Fake("gemini", lambda p: {"old": ["conversation:old#0"], "new": ["conversation:new#0"]})
    r = refs()
    gaps = link_changes(r, [HISTORY], linker)
    assert gaps == []
    assert r[("b", "conversation:old")]["nuggets"][0]["superseded_by"] == "conversation:new#0"
    assert r[("b", "conversation:old")]["nuggets"][1]["superseded_by"] is None
    assert r[("b", "conversation:new")]["nuggets"][0]["superseded_by"] is None


def test_link_rejects_backwards_or_foreign_ids_and_reports_gaps():
    # The linker swaps old and new: a later nugget may never be superseded by an earlier one.
    backwards = Fake("gemini", lambda p: {"old": ["conversation:new#0"], "new": ["conversation:old#0"]})
    r = refs()
    gaps = link_changes(r, [HISTORY], backwards)
    assert all(n["superseded_by"] is None for ref in r.values() for n in ref["nuggets"])
    assert len(gaps) == 1 and gaps[0]["subject"] == "reranker candidate cap"
    # A history whose state has no nugget at all is a gap for the audit, not an error.
    empty = Fake("gemini", lambda p: {"old": [], "new": ["conversation:new#0"]})
    assert len(link_changes(refs(), [HISTORY], empty)) == 1


def test_long_documents_reach_the_writers_in_windows_and_nothing_is_lost():
    import re
    from memdrift.reference import WINDOW_CHARS
    paras = [f"Paragraph {i}: decision {i} was made. " + "x" * 900 for i in range(400)]  # ~370k chars
    doc = {**DOC, "id": "conversation:long", "text": "\n\n".join(paras)}

    def answer(prompt):  # one nugget per window: the first paragraph number it sees
        body = prompt.split("<<<", 1)[1]
        return {"nuggets": [{"text": f"Decision {re.search(r'Paragraph (\d+)', body).group(1)} was made.",
                             "importance": "vital", "changeable": False}]}

    ws = [Fake(f"w{i}", answer) for i in range(3)]
    merger = Fake("m", lambda p: {"clusters": []})  # forgets everything: all kept as singletons
    ref = build_reference(doc, MISSION, writers=ws, merger=merger)
    n_windows = len(ws[0].calls)
    assert n_windows >= len(doc["text"]) // WINDOW_CHARS  # every writer read the whole document, window by window
    assert all(len(c["prompt"].split("<<<", 1)[1]) <= WINDOW_CHARS + 2000 for c in ws[0].calls)
    assert any("Paragraph 399" in c["prompt"] for c in ws[0].calls)  # the end of the document is reached
    assert any("part 1 of" in c["prompt"] for c in ws[0].calls)
    firsts = [int(re.search(r"Decision (\d+)", n["text"]).group(1)) for n in ref["nuggets"]]
    assert firsts == sorted(firsts)  # windows run at the same time, but nuggets keep document order
    assert len(merger.calls) == n_windows  # merged window by window
    assert len(ref["nuggets"]) == 3 * n_windows
    assert len({n["id"] for n in ref["nuggets"]}) == len(ref["nuggets"])  # ids stay unique across windows


def test_short_documents_are_one_window_with_an_unchanged_prompt():
    w = writer("gemini", [])
    build_reference(DOC, MISSION, writers=[w], merger=MERGER)
    assert len(w.calls) == 1 and "part 1 of" not in w.calls[0]["prompt"]


def test_ref_id_suffix_copied_from_the_mission_is_stripped():
    w = writer("gemini", [{"text": "PR #64 awaits owner approval (REF-ID: conversation:67d1b4ee-6099).", "importance": "vital",
                           "changeable": True}])
    ref = build_reference(DOC, MISSION, writers=[w], merger=Fake("m", lambda p: {"clusters": []}))
    assert ref["nuggets"][0]["text"] == "PR #64 awaits owner approval."


def test_a_change_inside_one_document_links_within_it():
    # Two successive states in the same conversation: the history's order decides, not the date.
    same = {"bank": "b", "subject": "reranker candidate cap", "states": [
        {"state": "300", "document_id": "conversation:new"}, {"state": "100", "document_id": "conversation:new"}]}
    r = refs()
    r[("b", "conversation:new")]["nuggets"].append({"id": "conversation:new#9", "text": "Earlier the cap was 300.",
                                                    "superseded_by": None})
    ok = Fake("gemini", lambda p: {"old": ["conversation:new#9"], "new": ["conversation:new#0"]})
    assert link_changes(r, [same], ok) == []
    assert {n["id"]: n["superseded_by"] for n in r[("b", "conversation:new")]["nuggets"]}["conversation:new#9"] == "conversation:new#0"
    # A nugget can never supersede itself.
    selfish = Fake("gemini", lambda p: {"old": ["conversation:new#0"], "new": ["conversation:new#0"]})
    assert len(link_changes(refs(), [same], selfish)) == 1


def test_inline_ref_ids_are_stripped_too():
    from memdrift.reference import _clean
    assert _clean("In REF-ID: conversation:022b7ea2-4bf5, the cap moved to 100.") == "The cap moved to 100."
    assert _clean("As of 2026-11-28, REF-ID: conversation:88f28bb1-3f3f records the cap as 100.") == "As of 2026-11-28, records the cap as 100."
    assert _clean("As of 2026-11-27, in REF-ID: conversation:022b7ea2-4bf5 the cap is 100.") == "As of 2026-11-27, the cap is 100."
    assert _clean("Cap is 100 (REF-ID: conversation:x).") == "Cap is 100."

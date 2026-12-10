"""Seam: find_candidates(client, banks) -> candidate change histories (DESIGN.md §3)."""

from memdrift.changes import find_candidates

BANK = "coding-agent::project-c"


class FakeHindsight:
    """Same interface as HindsightClient: observations searchable by text, facts by id."""

    def __init__(self, observations: list[dict], facts: dict[str, dict]):
        self.observations = observations
        self.facts = facts
        self.queries: list[str] = []

    def search_observations(self, bank: str, q: str) -> list[dict]:
        self.queries.append(q)
        return [o for o in self.observations if o["bank"] == bank and q.lower() in o["text"].lower()]

    def get_memory(self, bank: str, memory_id: str) -> dict:
        return self.facts[memory_id]


def fact(fid: str, doc: str | None, mentioned: str, occurred: str | None = None) -> dict:
    return {"id": fid, "document_id": doc, "mentioned_at": mentioned, "occurred_start": occurred, "fact_type": "world",
            "text": f"fact {fid}"}


FACTS = {
    "f1": fact("f1", "conversation:a", "2026-11-03T10:00:00+00:00", "2026-11-03T00:00:00+00:00"),
    "f2": fact("f2", "conversation:b", "2026-12-06T21:30:00+00:00"),
    "f3": fact("f3", "conversation:c", "2026-11-18T09:00:00+00:00"),
    "f4": fact("f4", "conversation:c", "2026-11-18T09:05:00+00:00"),
    "f5": fact("f5", "initiative-marker-kp-123", "2026-11-20T00:00:00+00:00"),
    "f6": fact("f6", None, "2026-11-20T00:00:00+00:00"),
}
OBS = [
    # Two documents, given out of order: a real change across documents.
    {"bank": BANK, "id": "o1", "source_memory_ids": ["f2", "f1"],
     "text": "Reflect uses openai-codex as of December 6, 2026; previously it used chatgpt."},
    # Same change found again through another search term: must not be duplicated.
    {"bank": BANK, "id": "o1", "source_memory_ids": ["f2", "f1"],
     "text": "Reflect uses openai-codex as of December 6, 2026; previously it used chatgpt."},
    # Both facts from one document: a change inside a document, not a change history.
    {"bank": BANK, "id": "o2", "source_memory_ids": ["f3", "f4"], "text": "The cap was lowered from 300 to 100."},
    # Only one real document once meta documents and orphan facts are dropped.
    {"bank": BANK, "id": "o3", "source_memory_ids": ["f3", "f5", "f6"], "text": "Previously MiniLM; now hs-rerank-1."},
    # No change language at all.
    {"bank": BANK, "id": "o4", "source_memory_ids": ["f1", "f3"], "text": "The bench uses its own Codex login."},
]


def test_finds_changes_that_span_documents_in_date_order():
    cands = find_candidates(FakeHindsight(OBS, FACTS), [BANK])
    assert [c["observation_id"] for c in cands] == ["o1"]
    c = cands[0]
    assert c["bank"] == BANK
    assert [d["id"] for d in c["documents"]] == ["conversation:a", "conversation:b"]  # oldest first
    assert c["documents"][0]["date"] < c["documents"][1]["date"]
    assert sorted(c["fact_ids"]) == ["f1", "f2"]
    assert "previously" in c["text"]


def test_searches_with_change_language_and_skips_unrelated_observations():
    client = FakeHindsight(OBS, FACTS)
    cands = find_candidates(client, [BANK])
    assert "o4" not in {c["observation_id"] for c in cands}
    assert any(q in client.queries for q in ("previously", "no longer", "switched", "replaced"))


def test_caps_candidates_per_bank_preferring_more_documents():
    many = [{"bank": BANK, "id": f"m{i}", "source_memory_ids": ["f1", "f2"] + (["f3"] if i % 2 else []),
             "text": f"Previously X{i}; now Y{i}."} for i in range(10)]
    cands = find_candidates(FakeHindsight(many, FACTS), [BANK], per_bank=4)
    assert len(cands) == 4
    assert all(len(c["documents"]) == 3 for c in cands)


# --- structuring a candidate into states (LLM output checked by code) --------------------------

from memdrift.changes import propose  # noqa: E402

CAND = {"bank": BANK, "observation_id": "o1", "text": OBS[0]["text"], "fact_ids": ["f1", "f2"],
        "documents": [{"id": "conversation:a", "date": "2026-11-03T10:00:00+00:00"},
                      {"id": "conversation:b", "date": "2026-12-06T21:30:00+00:00"}]}


class Judge:
    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def call(self, prompt, schema, rubric, label=""):
        self.prompts.append(prompt)
        return {"json": self.answer}


def test_propose_orders_states_by_document_date_and_shows_the_facts():
    j = Judge({"is_change": True, "subject": "reflect provider", "why": "provider switched",
               "states": [{"state": "openai-codex", "document_id": "conversation:b"},
                          {"state": "chatgpt", "document_id": "conversation:a"}]})
    p = propose(CAND, FakeHindsight(OBS, FACTS), j)
    assert p["status"] == "proposed"
    assert [s["state"] for s in p["states"]] == ["chatgpt", "openai-codex"]
    assert [s["date"] for s in p["states"]] == sorted(s["date"] for s in p["states"])
    assert "fact f1" in j.prompts[0] and "conversation:a" in j.prompts[0]


def test_propose_drops_unknown_documents_and_rejects_non_changes():
    j = Judge({"is_change": True, "subject": "x", "why": "",
               "states": [{"state": "A", "document_id": "conversation:a"}, {"state": "B", "document_id": "conversation:zzz"}]})
    assert propose(CAND, FakeHindsight(OBS, FACTS), j)["status"] == "rejected"  # one real state left
    j2 = Judge({"is_change": False, "subject": "token paths", "why": "not a change", "states": []})
    assert propose(CAND, FakeHindsight(OBS, FACTS), j2)["status"] == "rejected"


def test_undated_facts_do_not_make_a_document_the_oldest():
    facts = {**FACTS, "u1": fact("u1", "conversation:z", None), "u2": fact("u2", "conversation:a", None)}
    obs = [{"bank": BANK, "id": "o9", "source_memory_ids": ["f2", "u2", "f1", "u1"],
            "text": "Reflect uses openai-codex now; previously chatgpt."}]
    [c] = find_candidates(FakeHindsight(obs, facts), [BANK])
    assert [d["id"] for d in c["documents"]] == ["conversation:a", "conversation:b"]  # z has no date: left out
    assert all(d["date"] for d in c["documents"])


def test_second_opinion_checks_a_proposal_and_keeps_corrections_to_its_documents():
    from memdrift.changes import second_opinion
    proposal = {"bank": BANK, "observation_id": "o1", "observation": OBS[0]["text"], "subject": "reflect provider",
                "why": "provider switched", "status": "proposed",
                "states": [{"state": "chatgpt", "document_id": "conversation:a", "date": "2026-11-03T10:00:00+00:00"},
                           {"state": "openai-codex", "document_id": "conversation:b", "date": "2026-12-06T21:30:00+00:00"}]}
    j = Judge({"verdict": "edit", "reason": "the first state is right but worded loosely",
               "states": [{"state": "chatgpt provider", "document_id": "conversation:a"},
                          {"state": "openai-codex", "document_id": "conversation:b"},
                          {"state": "made up", "document_id": "conversation:zzz"}]})
    op = second_opinion(proposal, CAND, FakeHindsight(OBS, FACTS), j)
    assert op["verdict"] == "edit" and op["reason"]
    assert [s["document_id"] for s in op["states"]] == ["conversation:a", "conversation:b"]  # unknown doc dropped
    assert op["states"][0]["date"] == "2026-11-03T10:00:00+00:00"  # dates come from the candidate, not the judge
    prompt = j.prompts[0]
    assert "chatgpt" in prompt and "provider switched" in prompt  # the judge sees the proposal it is checking
    assert "fact f1" in prompt and "fact f2" in prompt  # and the facts behind it


def test_accepting_second_opinions_applies_each_verdict():
    from memdrift.changes import accept_second_opinions
    s = lambda st, d, t: {"state": st, "document_id": d, "date": t}
    a, b, c = s("A", "doc:a", "2026-10-01"), s("B", "doc:b", "2026-11-01"), s("C", "doc:c", "2026-12-01")
    props = [
        {"observation_id": "keep", "status": "proposed", "states": [a, b], "second_opinion": {"verdict": "confirm", "reason": "", "states": [a, b]}},
        {"observation_id": "fix", "status": "proposed", "states": [a, b], "second_opinion": {"verdict": "edit", "reason": "", "states": [a, c]}},
        {"observation_id": "drop", "status": "proposed", "states": [a, b], "second_opinion": {"verdict": "reject", "reason": "", "states": []}},
        {"observation_id": "thin", "status": "proposed", "states": [a, b], "second_opinion": {"verdict": "edit", "reason": "", "states": [a]}},
        {"observation_id": "none", "status": "proposed", "states": [a, b], "second_opinion": {"verdict": "", "reason": "x", "states": []}},
        {"observation_id": "old", "status": "rejected", "states": [a, b], "second_opinion": {"verdict": "confirm", "reason": "", "states": [a, b]}},
    ]
    out = {h["observation_id"]: h for h in accept_second_opinions(props)}
    assert set(out) == {"keep", "fix"}  # an edit left with one document is no history; no opinion means no decision
    assert out["fix"]["states"] == [a, c] and out["fix"]["edited"] is True
    assert out["keep"]["status"] == "confirmed" and out["keep"]["confirmed_by"] == "claude-second-opinion"

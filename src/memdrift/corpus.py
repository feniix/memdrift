"""Corpus v1: choosing the source documents (DESIGN.md §3).

Selection is stratified so that no bank or document type dominates:
- each bank gets a floor (10 documents, or all it has), and the rest of the target is shared
  in proportion to the square root of its eligible documents (project-b has 25x project-c's
  documents, but should not get 25x the say);
- inside a bank, the quota is shared across document types (conversation, chat, shaped,
  survey-baseline, gitlog, ...) in proportion to their counts, at least one each while it lasts;
- `required` documents (those of confirmed change histories) are always included and count
  towards their bank's quota.

Meta documents (initiative markers, corrections) are excluded: they are written by the memory
plugin about the memory, not project history. So are documents outside the length range, and
documents that produced no facts in production.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict

EXCLUDED_KIND_PREFIXES = ("initiative-marker", "correction-")
MIN_CHARS = 800
MAX_CHARS = 60_000
BANK_FLOOR = 10


def kind_of(doc_id: str) -> str:
    """Document type from its id. Ids without a "kind:" prefix are named one-off documents:
    survey pages (repository-*) are one type, anything else is a note."""
    if ":" in doc_id:
        return doc_id.split(":", 1)[0]
    return "survey" if doc_id.startswith("repository-") else "note"


def eligible(doc: dict) -> bool:
    if doc["id"].startswith(EXCLUDED_KIND_PREFIXES):
        return False
    if not MIN_CHARS <= int(doc["text_length"]) <= MAX_CHARS:
        return False
    return int(doc.get("memory_unit_count") or 0) > 0


def _largest_remainder(total: int, weights: dict[str, float], caps: dict[str, int], floors: dict[str, int]) -> dict[str, int]:
    """Share `total` by weight, respecting per-key floors and caps."""
    alloc = {k: min(floors.get(k, 0), caps[k]) for k in weights}
    remaining = total - sum(alloc.values())
    while remaining > 0:
        open_keys = [k for k in weights if alloc[k] < caps[k]]
        if not open_keys:
            break
        wsum = sum(weights[k] for k in open_keys) or 1.0
        shares = {k: remaining * weights[k] / wsum for k in open_keys}
        given = 0
        for k in open_keys:
            add = min(int(shares[k]), caps[k] - alloc[k])
            alloc[k] += add
            given += add
        if given == 0:  # hand out the remainder one at a time, largest fractional share first
            k = max(open_keys, key=lambda x: (shares[x] - int(shares[x]), weights[x], x))
            alloc[k] += 1
            given = 1
        remaining -= given
    return alloc


def select_documents(listings: dict[str, list[dict]], target: int = 100, seed: int = 1,
                     required: list[tuple[str, str]] | None = None) -> list[dict]:
    """Choose `target` documents across banks and document types. Deterministic for a seed.

    listings: bank id -> document summaries as the Hindsight documents API returns them
    (id, created_at, text_length, memory_unit_count).
    Returns [{"bank", "id", "kind", "created_at", "text_length"}], sorted by bank then date.
    """
    required = required or []
    req_by_bank: dict[str, set[str]] = defaultdict(set)
    for bank, doc_id in required:
        req_by_bank[bank].add(doc_id)
    pool: dict[str, list[dict]] = {}
    for bank, docs in listings.items():
        # Required documents are in whatever their length or fact count: a history needs them.
        pool[bank] = sorted((d for d in docs if eligible(d) or d["id"] in req_by_bank[bank]), key=lambda d: d["id"])
    for bank, ids in req_by_bank.items():
        missing = ids - {d["id"] for d in pool.get(bank, [])}
        if missing:
            raise ValueError(f"required documents not in the {bank} listing: {sorted(missing)}")

    banks = [b for b in pool if pool[b]]
    caps = {b: len(pool[b]) for b in banks}
    floors = {b: max(min(BANK_FLOOR, caps[b]), len(req_by_bank[b])) for b in banks}
    quota = _largest_remainder(target, {b: math.sqrt(caps[b]) for b in banks}, caps, floors)

    chosen: list[dict] = []
    for bank in banks:
        by_kind: dict[str, list[dict]] = defaultdict(list)
        for d in pool[bank]:
            by_kind[kind_of(d["id"])].append(d)
        req_docs = [d for d in pool[bank] if d["id"] in req_by_bank[bank]]
        req_kinds = defaultdict(int)
        for d in req_docs:
            req_kinds[kind_of(d["id"])] += 1
        kinds = sorted(by_kind)
        kind_caps = {k: len(by_kind[k]) for k in kinds}
        # Required documents first, then one of each other kind (largest first) while the quota lasts.
        kind_floors = {k: req_kinds[k] for k in kinds}
        for k in sorted(kinds, key=lambda k: (-kind_caps[k], k)):
            if kind_floors[k] == 0 and sum(kind_floors.values()) < quota[bank]:
                kind_floors[k] = 1
        kind_quota = _largest_remainder(quota[bank], {k: float(kind_caps[k]) for k in kinds}, kind_caps, kind_floors)
        for kind in kinds:
            picked = [d for d in by_kind[kind] if d["id"] in req_by_bank[bank]]
            rest = [d for d in by_kind[kind] if d["id"] not in req_by_bank[bank]]
            rng = random.Random(f"{seed}:{bank}:{kind}")
            n_more = max(0, kind_quota[kind] - len(picked))
            picked += rng.sample(rest, min(n_more, len(rest)))
            for d in picked:
                chosen.append({"bank": bank, "id": d["id"], "kind": kind, "created_at": d["created_at"],
                               "text_length": int(d["text_length"])})
    chosen.sort(key=lambda d: (d["bank"], d["created_at"], d["id"]))
    return chosen

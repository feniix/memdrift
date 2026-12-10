"""Approval passes through the blind labelling page (DESIGN.md §3, §8).

to_label_items turns records (change histories, probes, questions, nuggets) into a labelling
set: a confirm/reject verdict, an optional edit box, and a note. from_labels reads the answers
back and returns only the confirmed records, with any edit applied.

`editable` names the record field the edit box replaces. A name ending in "_json" means the
field is structured: the edit is parsed as JSON and stored under the name without the suffix.
An empty edit means "keep as is".
"""

from __future__ import annotations

import json
from typing import Callable


def to_label_items(set_name: str, records: list[dict], show: Callable[[dict], list[dict]],
                   editable: str | None = None, instructions: str = "", ordered: bool = False) -> dict:
    fields = [{"name": "verdict", "choices": ["confirm", "reject"]}]
    if editable:
        fields.append({"name": "edit", "type": "text",
                       "help": "Leave empty to keep as shown; otherwise the corrected version"
                               + (" (JSON)" if editable.endswith("_json") else "")})
    return {"set": set_name, "instructions": instructions, "fields": fields, "ordered": ordered,
            "items": [{"id": r["key"], "show": show(r)} for r in records]}


def from_labels(records: list[dict], labels: dict, editable: str | None = None) -> list[dict]:
    answers = labels.get("labels", labels)
    kept = []
    for r in records:
        a = answers.get(r["key"])
        if not a or a.get("verdict") != "confirm":
            continue
        out = {**r, "status": "confirmed", "review_note": a.get("note", "")}
        edit = (a.get("edit") or "").strip()
        if editable and edit:
            if editable.endswith("_json"):
                out[editable[: -len("_json")]] = json.loads(edit)
            else:
                out[editable] = edit
            out["edited"] = True
        kept.append(out)
    return kept

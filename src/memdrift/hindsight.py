"""Read-only client for a Hindsight server (production by default).

Phase 1 only reads: document listings and texts, observations and the facts behind them.
Nothing here writes to a bank. Writing (replays into bench banks) belongs to phase 2 and
goes to the bench container, never production.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Callable


def _get(url: str, timeout: float = 60) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


class HindsightClient:
    def __init__(self, base_url: str = "http://localhost:8888", get: Callable[[str], dict] = _get):
        self.base = base_url.rstrip("/")
        self.get = get

    def _bank(self, bank: str) -> str:
        return f"{self.base}/v1/default/banks/{urllib.parse.quote(bank, safe='')}"

    def _paged(self, url: str, page: int = 500) -> list[dict]:
        items, offset = [], 0
        sep = "&" if "?" in url else "?"
        while True:
            data = self.get(f"{url}{sep}limit={page}&offset={offset}")
            got = data["items"]
            items += got
            offset += len(got)  # the server may cap the page below what was asked
            total = data.get("total")
            if not got or (total is not None and offset >= total) or (total is None and len(got) < page):
                return items

    def list_documents(self, bank: str) -> list[dict]:
        return self._paged(f"{self._bank(bank)}/documents")

    def get_document(self, bank: str, doc_id: str) -> dict:
        return self.get(f"{self._bank(bank)}/documents/{urllib.parse.quote(doc_id, safe='')}")

    def search_observations(self, bank: str, q: str) -> list[dict]:
        return self._paged(f"{self._bank(bank)}/memories/list?type=observation&q={urllib.parse.quote(q)}")

    def get_memory(self, bank: str, memory_id: str) -> dict:
        return self.get(f"{self._bank(bank)}/memories/{urllib.parse.quote(memory_id, safe='')}")

    def get_config(self, bank: str) -> dict:
        d = self.get(f"{self._bank(bank)}/config")
        return d.get("config", d)

    def list_pages(self, bank: str) -> list[dict]:
        """Every page in full: the listing leaves source_query and trigger empty, so each is read by id."""
        listed = self._paged(f"{self._bank(bank)}/mental-models", page=200)
        return [self.get(f"{self._bank(bank)}/mental-models/{urllib.parse.quote(p['id'], safe='')}") for p in listed]

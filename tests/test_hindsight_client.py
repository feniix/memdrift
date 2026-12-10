"""Seam: HindsightClient listings page through the whole bank, whatever page size the server allows."""

from memdrift.hindsight import HindsightClient


def test_paging_survives_a_server_page_cap():
    rows = [{"id": str(i)} for i in range(250)]

    def get(url):
        offset = int(url.split("offset=")[1])
        return {"items": rows[offset:offset + 100], "total": len(rows)}  # server caps limit at 100

    assert len(HindsightClient(get=get).list_documents("b")) == 250


def test_config_and_pages_are_read_from_the_bank():
    from memdrift.hindsight import HindsightClient
    seen = []

    def get(url):
        seen.append(url)
        if url.endswith("/config"):
            return {"bank_id": "b", "config": {"retain_extraction_mode": "concise"}}
        if url.endswith("/mental-models/mm-1"):
            return {"id": "mm-1", "name": "Core concepts", "source_query": "What are the core concepts?"}
        return {"items": [{"id": "mm-1", "name": "Core concepts", "source_query": None}], "total": 1}

    c = HindsightClient("http://h", get=get)
    assert c.get_config("coding-agent::x") == {"retain_extraction_mode": "concise"}
    assert [p["source_query"] for p in c.list_pages("coding-agent::x")] == ["What are the core concepts?"]
    assert all("coding-agent%3A%3Ax" in u for u in seen)

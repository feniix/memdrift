"""The labelling page: blindness, validation, persistence, local-only access."""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from memdrift.labelpage import Store, make_handler

ITEMS = {
    "set": "fact-labels",
    "instructions": "Label each fact against the document.",
    "fields": [{"name": "support", "choices": ["supported", "contradicted", "unsupported"]},
               {"name": "standalone", "choices": ["feasible", "infeasible"]}],
    "items": [{"id": f"f{i}", "show": [{"title": "Fact", "text": f"fact {i}"}],
               "config": "gpt-6.1-sol", "judge": {"support": "supported"}} for i in range(5)],
}


@pytest.fixture
def server(tmp_path):
    items = tmp_path / "items.json"
    items.write_text(json.dumps(ITEMS))
    labels = tmp_path / "labels.json"
    store = Store(items, labels, seed=1)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = srv.server_address[1]
    srv.RequestHandlerClass = make_handler(store, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield port, labels, items
    srv.shutdown()


def request(port, method, path, body=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port)
    headers = {"Host": host or f"127.0.0.1:{port}", "Content-Type": "application/json"}
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    r = c.getresponse()
    return r.status, r.read()


def test_items_are_blind_and_shuffled(server):
    port, _, _ = server
    status, body = request(port, "GET", "/api/items")
    data = json.loads(body)
    assert status == 200
    assert all(set(it) == {"id", "show"} for it in data["items"])  # no config, no judge labels
    assert b"gpt-6.1-sol" not in body
    assert [it["id"] for it in data["items"]] != [f"f{i}" for i in range(5)]


def test_labels_validate_and_persist(server, tmp_path):
    port, labels, items = server
    assert request(port, "POST", "/api/label", {"id": "f1", "label": {"support": "maybe", "standalone": "feasible"}})[0] == 400
    assert request(port, "POST", "/api/label", {"id": "nope", "label": {"support": "supported", "standalone": "feasible"}})[0] == 400
    ok = {"id": "f1", "label": {"support": "contradicted", "standalone": "infeasible", "note": "dates differ", "extra": "x"}}
    assert request(port, "POST", "/api/label", ok)[0] == 200
    saved = json.loads(labels.read_text())["labels"]["f1"]
    assert saved["support"] == "contradicted" and saved["note"] == "dates differ" and "extra" not in saved
    # A restart resumes from the file.
    assert Store(items, labels, seed=1).doc["labels"]["f1"]["standalone"] == "infeasible"
    status, body = request(port, "GET", "/api/labels")
    assert json.loads(body)["f1"]["support"] == "contradicted"


def test_foreign_host_header_is_rejected(server):
    port, _, _ = server
    assert request(port, "GET", "/api/items", host="evil.example:80")[0] == 403
    assert request(port, "GET", "/")[0] == 200


def test_text_fields_are_optional_free_text(tmp_path):
    spec = {"set": "change-histories", "fields": [{"name": "verdict", "choices": ["confirm", "reject"]},
                                                 {"name": "edit", "type": "text"}],
            "items": [{"id": "h1", "show": [{"title": "Subject", "text": "cap"}]}]}
    items = tmp_path / "i.json"
    items.write_text(json.dumps(spec))
    store = Store(items, tmp_path / "l.json", seed=1)
    store.put("h1", {"verdict": "confirm"})  # edit left empty
    assert store.doc["labels"]["h1"]["edit"] == ""
    store.put("h1", {"verdict": "confirm", "edit": '[{"state": "120"}]'})
    assert store.doc["labels"]["h1"]["edit"] == '[{"state": "120"}]'
    with pytest.raises(ValueError):
        store.put("h1", {"verdict": "maybe"})


def test_an_ordered_set_keeps_its_order(tmp_path):
    # Approval passes put the items most worth a look first; only measurement sets are shuffled.
    spec = {**ITEMS, "ordered": True}
    items = tmp_path / "i.json"
    items.write_text(json.dumps(spec))
    store = Store(items, tmp_path / "l.json", seed=1)
    assert [it["id"] for it in store.public["items"]] == [f"f{i}" for i in range(5)]


def test_quick_sets_and_pane_highlights_reach_the_page(tmp_path):
    spec = {"set": "audit", "quick": True, "fields": [{"name": "verdict", "choices": ["correct", "wrong"]}],
            "items": [{"id": "n1", "show": [{"title": "Passage", "text": "abc DEF ghi", "mark": [4, 7]},
                                            {"title": "Whole document", "text": "long", "collapsed": True}],
                       "judge": "secret"}]}
    items = tmp_path / "i.json"
    items.write_text(json.dumps(spec))
    store = Store(items, tmp_path / "l.json", seed=1)
    assert store.public["quick"] is True
    assert store.public["items"][0]["show"][0]["mark"] == [4, 7]
    assert "judge" not in store.public["items"][0]  # still blind

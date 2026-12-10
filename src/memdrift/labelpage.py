"""Local-only blind labelling page for the maintainer's human check (DESIGN.md §8).

    uv run python -m memdrift.labelpage ITEMS.json LABELS.json [--port 8765] [--seed 1]

ITEMS.json:
    {"set": "fact-labels", "instructions": "...",
     "fields": [{"name": "support", "choices": ["supported", "contradicted", "unsupported"]}, ...],
     "items": [{"id": "x1", "show": [{"title": "Source document", "text": "..."},
                                     {"title": "Fact", "text": "..."}]}, ...]}

Only `id` and `show` are ever sent to the browser, so whatever else an item carries (which
configuration produced it, the judges' labels) stays blind. Items are shuffled by --seed,
unless the set says "ordered": true (approval passes that put the items worth a look first).
Labels are written to LABELS.json after every answer (atomically), so closing the page loses
nothing and reopening resumes. The server binds 127.0.0.1 and rejects other Host headers, so
bank content never leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .cache import write_atomic

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind labelling</title>
<style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--muted:#6b6b66;--panel:#fff;--line:#deded8;--accent:#2f5d8a;--done:#2e7d4f}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#e8e8e3;--muted:#9a9a93;--panel:#1f1f1d;--line:#34342f;--accent:#7fa8d1;--done:#6fbf8e}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header b{font-size:16px}#progress{color:var(--muted)}main{max-width:1100px;margin:0 auto;padding:16px}
.inst{color:var(--muted);white-space:pre-wrap;margin-bottom:12px}
.pane{background:var(--panel);border:1px solid var(--line);border-radius:6px;margin-bottom:12px}
.pane h3{margin:0;padding:8px 12px;font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);border-bottom:1px solid var(--line)}
.pane pre{margin:0;padding:12px;white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,monospace;max-height:55vh;overflow:auto}
fieldset{border:1px solid var(--line);border-radius:6px;margin:0 0 10px;padding:8px 12px}legend{font-weight:600;padding:0 4px}
label{display:inline-block;margin:4px 14px 4px 0;cursor:pointer}textarea{width:100%;min-height:48px;background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px}
.bar{display:flex;gap:8px;margin-top:10px}button{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:8px 14px;font-size:14px;cursor:pointer}
button.secondary{background:transparent;color:var(--accent);border:1px solid var(--accent)}button:disabled{opacity:.4;cursor:default}
.saved{color:var(--done)}mark{background:#f5d76e;color:#1d1d1b;padding:1px 0}
details.pane summary{padding:8px 12px;cursor:pointer;color:var(--muted);font-size:13px;text-transform:uppercase;letter-spacing:.04em}
</style></head><body>
<header><b id="set"></b><span id="progress"></span><span id="status"></span></header>
<main><div class="inst" id="inst"></div><div id="panes"></div><form id="form"></form>
<textarea id="note" placeholder="Note (optional)"></textarea>
<div class="bar"><button class="secondary" id="prev">Previous</button><button id="save">Save and next</button>
<button class="secondary" id="next">Skip</button><button class="secondary" id="todo">Next unlabelled</button></div></main>
<script>
let data, labels = {}, i = 0;
const $ = id => document.getElementById(id);
function el(tag, text){const e=document.createElement(tag); if(text!==undefined) e.textContent=text; return e;}
async function load(){
  data = await (await fetch('/api/items')).json();
  labels = await (await fetch('/api/labels')).json();
  $('set').textContent = data.set; $('inst').textContent = data.instructions || '';
  const first = data.items.findIndex(it => !labels[it.id]); i = first < 0 ? 0 : first; render();
}
function render(){
  const it = data.items[i], have = labels[it.id] || {};
  const done = data.items.filter(x => labels[x.id]).length;
  $('progress').textContent = `item ${i+1} of ${data.items.length} \\u00b7 ${done} labelled`;
  $('status').textContent = labels[it.id] ? 'saved' : ''; $('status').className = 'saved';
  const panes = $('panes'); panes.replaceChildren();
  for (const s of it.show){
    const pre = el('pre');
    if (s.mark){ const m = el('mark', s.text.slice(s.mark[0], s.mark[1]));
      pre.append(document.createTextNode(s.text.slice(0, s.mark[0])), m, document.createTextNode(s.text.slice(s.mark[1]))); }
    else pre.textContent = s.text;
    let p;
    if (s.collapsed){ p = el('details'); p.className='pane'; const sm = el('summary', s.title); p.append(sm, pre); }
    else { p = el('div'); p.className='pane'; p.append(el('h3', s.title), pre); }
    panes.append(p);
    const mk = pre.querySelector('mark'); if (mk) setTimeout(() => mk.scrollIntoView({block: 'center'}), 0);
  }
  const form = $('form'); form.replaceChildren();
  data.fields.forEach((f, fi) => {
    const fs = el('fieldset'); fs.append(el('legend', f.name));
    if (f.help) fs.append(el('div', f.help));
    if (f.type === 'text'){ const t = el('textarea'); t.name = f.name; t.dataset.field = f.name; t.rows = 8;
      t.value = have[f.name] || ''; fs.append(t); form.append(fs); return; }
    f.choices.forEach((c, ci) => {
      const lab = el('label'); const r = el('input'); r.type='radio'; r.name=f.name; r.value=c;
      r.checked = have[f.name] === c; lab.append(r, ' ' + (fi===0 ? `${ci+1}. ` : '') + c); fs.append(lab);
    });
    form.append(fs);
  });
  $('note').value = have.note || '';
  $('prev').disabled = i === 0; $('next').disabled = i === data.items.length - 1;
}
async function save(){
  const it = data.items[i], rec = {};
  for (const f of data.fields){
    if (f.type === 'text'){ rec[f.name] = document.querySelector(`textarea[data-field="${f.name}"]`).value; continue; }
    const c = document.querySelector(`input[name="${f.name}"]:checked`);
    if (!c){ $('status').textContent = `choose ${f.name}`; $('status').className=''; return false; } rec[f.name] = c.value;}
  rec.note = $('note').value;
  const r = await fetch('/api/label', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({id: it.id, label: rec})});
  if (!r.ok){ $('status').textContent = 'save failed'; return false; }
  labels[it.id] = rec; return true;
}
$('save').onclick = async () => { if (await save() && i < data.items.length - 1){ i++; } render(); };
$('prev').onclick = () => { if (i > 0){ i--; render(); } };
$('next').onclick = () => { if (i < data.items.length - 1){ i++; render(); } };
$('todo').onclick = () => { const k = data.items.findIndex((it, j) => j > i && !labels[it.id]); if (k >= 0){ i = k; render(); } };
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'TEXTAREA') return;
  const n = parseInt(e.key, 10), f = data && data.fields.find(x => x.type !== 'text');
  if (f && n >= 1 && n <= f.choices.length){ document.querySelectorAll(`input[name="${f.name}"]`)[n-1].checked = true;
    if (data.quick){ $('save').click(); } }  // quick sets: one keypress answers and moves on
  if (e.key === 'Enter'){ $('save').click(); }
});
load();
</script></body></html>
"""


class Store:
    def __init__(self, items_path: Path, labels_path: Path, seed: int):
        spec = json.loads(items_path.read_text())
        items = [{"id": it["id"], "show": it["show"]} for it in spec["items"]]
        if len({it["id"] for it in items}) != len(items):
            raise ValueError("item ids must be unique")
        if not spec.get("ordered"):  # measurement sets are shuffled; approval passes may set an order
            random.Random(seed).shuffle(items)
        self.public = {"set": spec["set"], "instructions": spec.get("instructions", ""),
                       "fields": spec["fields"], "items": items, "quick": bool(spec.get("quick"))}
        self.fields = {f["name"]: set(f["choices"]) for f in spec["fields"] if f.get("type") != "text"}
        self.text_fields = [f["name"] for f in spec["fields"] if f.get("type") == "text"]
        self.ids = {it["id"] for it in items}
        self.labels_path = labels_path
        self.lock = threading.Lock()
        self.doc = json.loads(labels_path.read_text()) if labels_path.exists() else {"set": spec["set"], "labels": {}}

    def put(self, item_id: str, label: dict) -> None:
        if item_id not in self.ids:
            raise ValueError("unknown item")
        for name, choices in self.fields.items():
            if label.get(name) not in choices:
                raise ValueError(f"bad value for {name}")
        clean = {name: label[name] for name in self.fields}
        for name in self.text_fields:
            clean[name] = str(label.get(name) or "")[:20000]
        clean["note"] = str(label.get("note", ""))[:2000]
        clean["t"] = time.time()
        with self.lock:
            self.doc["labels"][item_id] = clean
            write_atomic(self.labels_path, json.dumps(self.doc, indent=1, ensure_ascii=False))


def make_handler(store: Store, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep bank content out of the terminal log
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _host_ok(self) -> bool:
            if self.headers.get("Host") in allowed_hosts:
                return True
            self._send(403, b"forbidden", "text/plain")
            return False

        def do_GET(self):
            if not self._host_ok():
                return
            if self.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/items":
                self._send(200, json.dumps(store.public).encode(), "application/json")
            elif self.path == "/api/labels":
                labels = {k: {f: v.get(f, "") for f in [*store.fields, *store.text_fields, "note"]}
                          for k, v in store.doc["labels"].items()}
                self._send(200, json.dumps(labels).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if not self._host_ok():
                return
            if self.path != "/api/label":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(min(n, 1_000_000)))
                store.put(str(body["id"]), dict(body["label"]))
            except (ValueError, KeyError, TypeError) as e:
                return self._send(400, str(e).encode(), "text/plain")
            self._send(200, b"{}", "application/json")

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("items", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    store = Store(args.items, args.labels, args.seed)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, args.port))
    print(f"Labelling {store.public['set']}: {len(store.ids)} items -> {args.labels}")
    print(f"Open http://127.0.0.1:{args.port}/  (Ctrl-C to stop; labels are saved after each answer)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

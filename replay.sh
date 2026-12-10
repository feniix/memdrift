#!/bin/bash
# replay.sh RUN [LANE...] — one baseline replay of corpus v1 on the throwaway bench (DESIGN.md §9).
#   RUN    pilot | run1 | run2 (outputs: $MEMDRIFT_HOME/score/baseline-v1/RUN/)
#   LANE   comma-separated bank short names, e.g. project-b or dotfiles,website; each lane runs as its
#          own process, at the same time as the others (logs: RUN/lane-N.log). No lane: every bank.
# Production's configuration (gpt-6.1-sol on every role through openai-codex, reasoning low, the
# hs-rerank-1 reranker) comes from the bench's base.env; the bench uses its own Codex login, never
# production's. Each run gets its own database volume, hindsight-v1-RUN-db, so its banks and
# snapshots stay apart; no existing volume is removed. Rerunning resumes where it stopped.
set -eu
RUN=$1; shift; LANES=("$@")
HERE=$(cd "$(dirname "$0")" && pwd)
export MEMDRIFT_HOME=${MEMDRIFT_HOME:-~/.local/state/memdrift}; D=$MEMDRIFT_HOME
MODEL=${BASELINE_MODEL:-gpt-6.1-sol}
OUT=$D/score/baseline-v1/$RUN
mkdir -p "$OUT"
cd "$D"
if grep -q ':8090' "$D/base.env" && ! ss -ltn | grep -q ':8090 '; then   # optional Codex proxy (see bench/base.env.example)
  nohup python3 -I "$HERE/bench/codex_proxy.py" 8090 >> "$D/proxy.log" 2>&1 &
  for _ in $(seq 1 20); do ss -ltn | grep -q ':8090 ' && break; sleep 1; done
  ss -ltn | grep -q ':8090 ' || { echo "proxy did not start"; exit 1; }
fi
if ! docker inspect -f '{{range .Mounts}}{{.Name}} {{end}}' hindsight-bench 2>/dev/null | grep -q "hindsight-v1-$RUN-db" \
   || [ "$(docker inspect -f '{{.State.Running}}' hindsight-bench 2>/dev/null)" != true ]; then
  ROLE=ALL WORKER=true VOL="hindsight-v1-$RUN-db" "$HERE/bench/up.sh" "$MODEL"
fi
if grep -q "LLM_PROVIDER=openai-codex" "$D/base.env"; then
  docker logs hindsight-bench 2>&1 | grep -q "Codex LLM verified: $MODEL" || { echo "codex not verified"; exit 1; }
fi
[ -f "$OUT/started_at" ] || date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/started_at"
cd "$HERE"
if [ ${#LANES[@]} -le 1 ]; then
  uv run python -u -m memdrift.build replay --run "$RUN" ${LANES[0]:+--banks "${LANES[0]}"}
else
  pids=()
  for i in "${!LANES[@]}"; do
    uv run python -u -m memdrift.build replay --run "$RUN" --banks "${LANES[$i]}" > "$OUT/lane-$i.log" 2>&1 &
    pids+=($!); echo "lane $i (${LANES[$i]}): pid $! -> $OUT/lane-$i.log"
  done
  fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || { echo "a lane failed; rerun the same command to resume"; exit 1; }
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/ended_at"
[ -f "$D/usage.jsonl" ] || exit 0
# Codex token usage for this run, from the proxy log, by time window.
python3 - "$D/usage.jsonl" "$OUT" <<'EOF'
import json, sys
from datetime import datetime
from pathlib import Path
out = Path(sys.argv[2])
t = lambda s: datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
t0, t1 = t((out / "started_at").read_text()), t((out / "ended_at").read_text())
rows = [r for r in map(json.loads, open(sys.argv[1])) if r.get("ts") and t0 <= t(r["ts"]) <= t1]
(out / "usage.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} Codex calls in this run")
EOF

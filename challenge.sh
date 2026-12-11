#!/bin/bash
# challenge.sh NAME [RUN...] — test one configuration against the frozen baseline (DESIGN.md §9, §12).
# The benchmark (corpus v1, baseline runs, rubric stage-labels-v2, Claude scoring) never changes; a
# challenger is only a config file, challengers/NAME.conf:
#   MODE=reflect|recall|all
#                      reflect: isolated reflect on baseline BASE's finished banks (default run2)
#                      recall:  isolated zero-LLM recall on baseline BASE's consolidated snapshots
#                      all:     full replay of every stage (RUN... default run1), worker on
#   MODEL=...          model id (not required for MODE=recall)
#   PROVIDER=...       Hindsight provider (not required for MODE=recall)
#   BASE_URL=...       provider endpoint (required unless PROVIDER=openai-codex or MODE=recall)
#   API_KEY_VAR=...    name of the env var holding the key (the key itself never goes in the repo)
#   EXTRA_BODY='{...}' optional JSON merged into every request (e.g. a thinking mode Hindsight
#                      does not know a newer model needs)
#   RECALL_BUDGET=mid  recall mode: recall budget (default mid)
#   RECALL_MAX_TOKENS=16000  recall mode: max_tokens (default 16000)
#   BENCH_ENV='...'    optional newline-separated HINDSIGHT_API_* overrides (embedder, reranker, etc.)
#   BASE=run2          reflect/recall mode: which baseline run's banks/snapshots to use
# Steps (each resumes when rerun): copy or create the challenger's own database volume
# (hindsight-chal-NAME[-RUN]-db; baseline volumes are only read), start the bench on it, run the
# stages, Claude-score the outputs ($0 Gemini), compare with the baseline.
# Outputs: $MEMDRIFT_HOME/score/challengers/NAME/ (compare.md under score/).
set -eu
NAME=$1; shift; RUNS=("$@")
HERE=$(cd "$(dirname "$0")" && pwd)
export MEMDRIFT_HOME=${MEMDRIFT_HOME:-~/.local/state/memdrift}; D=$MEMDRIFT_HOME
CONF=$HERE/challengers/$NAME.conf
[ -f "$CONF" ] || { echo "no $CONF"; exit 2; }
BASE=run2; BASE_URL=""; API_KEY_VAR=""; EXTRA_BODY=""
RECALL_BUDGET=mid; RECALL_MAX_TOKENS=16000; BENCH_ENV=""
. "$CONF"
if [ "$MODE" = recall ]; then
  MODEL=${MODEL:-none}
else
  [ -n "${MODEL:-}" ] || { echo "$CONF: MODEL is required for MODE=$MODE"; exit 2; }
  [ -n "${PROVIDER:-}" ] || { echo "$CONF: PROVIDER is required for MODE=$MODE"; exit 2; }
  # base.env may point every role at one endpoint (e.g. the Codex proxy), so any other provider must name its own.
  [ "$PROVIDER" = openai-codex ] || [ -n "$BASE_URL" ] || { echo "$CONF: BASE_URL is required for provider $PROVIDER"; exit 2; }
fi
OUT=$D/score/challengers/$NAME
mkdir -p "$OUT"; cp "$CONF" "$OUT/challenger.conf"
case "$MODE" in
  reflect) ROLES="REFLECT"; UPROLE=REFLECT; WORKER=false ;;
  recall) ROLES=""; UPROLE=RECALL; WORKER=false ;;
  all) ROLES="RETAIN CONSOLIDATION REFLECT MENTAL_MODEL_REFRESH"; UPROLE=ALL; WORKER=true ;;
  *) echo "MODE: reflect|recall|all"; exit 2 ;;
esac
# Provider / bench settings for the roles under test, in a private env file outside the repo.
ENVF=$OUT/provider.env
( umask 077
  for r in $ROLES; do
    echo "HINDSIGHT_API_${r}_LLM_PROVIDER=$PROVIDER"
    [ -n "$BASE_URL" ] && echo "HINDSIGHT_API_${r}_LLM_BASE_URL=$BASE_URL"
    [ -n "$EXTRA_BODY" ] && echo "HINDSIGHT_API_${r}_LLM_EXTRA_BODY=$EXTRA_BODY"
    [ -n "$API_KEY_VAR" ] && echo "HINDSIGHT_API_${r}_LLM_API_KEY=${!API_KEY_VAR:?$API_KEY_VAR is not set}"
  done
  [ -n "$BENCH_ENV" ] && printf '%s\n' "$BENCH_ENV"
  true ) > "$ENVF"
if grep -q ':8090' "$D/base.env" && ! ss -ltn | grep -q ':8090 '; then   # optional Codex proxy, for roles not under test
  nohup python3 -I "$HERE/bench/codex_proxy.py" 8090 >> "$D/proxy.log" 2>&1 &
  sleep 3
fi
start() {  # start VOL: the bench on the challenger's volume, unless it already runs there with these settings
  if docker inspect -f '{{range .Mounts}}{{.Name}} {{end}}' hindsight-bench 2>/dev/null | grep -qw "$1" \
     && [ "$(docker inspect -f '{{.State.Running}}' hindsight-bench 2>/dev/null)" = true ] \
     && cmp -s "$ENVF" "$ENVF.started"; then return; fi
  ROLE=$UPROLE WORKER=$WORKER VOL=$1 EXTRA_ENV_FILE=$ENVF "$HERE/bench/up.sh" "$MODEL"
  (umask 077; cp "$ENVF" "$ENVF.started")
  for r in $ROLES; do
    docker exec hindsight-bench printenv "HINDSIGHT_API_${r}_LLM_PROVIDER" | grep -qx "$PROVIDER" \
      || { echo "bench did not take the $r provider"; exit 1; }
  done
}
cd "$HERE"
if [ "$MODE" = recall ]; then
  if ! compgen -G "$D/score/baseline-v1/$BASE/recall/recall-*.json" >/dev/null; then
    echo "baseline has no recall results at $D/score/baseline-v1/$BASE/recall/"
    echo "run baseline recall first on its own volume:"
    echo "  ROLE=RECALL WORKER=false VOL=hindsight-v1-$BASE-recall-db $HERE/bench/up.sh none && uv run python -u -m memdrift.build recall-only --base $BASE"
    exit 1
  fi
  CFG_HASH=$(printf '%s\n%s\n%s\n' "$RECALL_BUDGET" "$RECALL_MAX_TOKENS" "$BENCH_ENV" | sha256sum | cut -c1-8)
  start "hindsight-chal-$NAME-recall-$CFG_HASH-db"
  uv run python -u -m memdrift.build recall-only --challenger "$NAME" --base "$BASE" \
    --recall-budget "$RECALL_BUDGET" --recall-max-tokens "$RECALL_MAX_TOKENS" --recall-config-hash "$CFG_HASH"
  rerrs=$(python3 - "$OUT/$BASE/recall" <<'PY'
import json, sys
from pathlib import Path
n = e = 0
for f in Path(sys.argv[1]).glob("recall-*.json"):
    for r in json.loads(f.read_text()).get("results", []):
        n += 1; e += bool(r.get("error"))
print(f"{e} {n}")
PY
  )
  set -- $rerrs
  echo "recall queries: $2, failed: $1"
  [ "$1" = 0 ] || [ "${ALLOW_FAILED:-0}" = 1 ] || { echo "rerun ./challenge.sh $NAME to retry failed recall queries, or set ALLOW_FAILED=1"; exit 1; }
  uv run python -u -m memdrift.build compare --challenger "$NAME"
  exit 0
fi
if [ "$MODE" = reflect ]; then
  VOL=hindsight-chal-$NAME-db
  if ! docker volume inspect "$VOL" >/dev/null 2>&1; then
    echo "copying hindsight-v1-$BASE-db -> $VOL (baseline volume is only read)"
    docker stop hindsight-bench >/dev/null 2>&1 || true
    docker volume create "$VOL" >/dev/null
    docker run --rm -v "hindsight-v1-$BASE-db":/from:ro -v "$VOL":/to alpine sh -c 'cp -a /from/. /to/'
  fi
  start "$VOL"
  uv run python -u -m memdrift.build reflect-only --challenger "$NAME" --base "$BASE"
else
  [ ${#RUNS[@]} -gt 0 ] || RUNS=(run1)
  for RUN in "${RUNS[@]}"; do
    start "hindsight-chal-$NAME-$RUN-db"
    uv run python -u -m memdrift.build replay --challenger "$NAME" --run "$RUN"
  done
fi
errs=$(python3 - "$OUT" <<'PY'
import json, sys
from pathlib import Path
n = e = 0
for f in Path(sys.argv[1]).glob("run*/reflect-*.json"):
    for a in json.loads(f.read_text())["answers"]:
        n += 1; e += bool(a.get("error"))
print(f"{e} {n}")
PY
)
set -- $errs
echo "answers: $2, failed: $1"
# A failure that persists after a rerun is the challenger's (e.g. a model that breaks Hindsight's
# tool schema): ALLOW_FAILED=1 scores it as the empty answer the user would have got.
[ "$1" = 0 ] || [ "${ALLOW_FAILED:-0}" = 1 ] || { echo "rerun ./challenge.sh $NAME to retry the failed answers; if they fail again, rerun with ALLOW_FAILED=1 to score them as empty answers"; exit 1; }
uv run python -u -m memdrift.build score --challenger "$NAME"
uv run python -u -m memdrift.build compare --challenger "$NAME"

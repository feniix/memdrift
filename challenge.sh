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
#   API_KEY_TARGET=... recall mode: target HINDSIGHT_API_* env var name for API_KEY_VAR (e.g. HINDSIGHT_API_EMBEDDINGS_API_KEY)
#   RECALL_PAID_CAP=.. recall mode: required user-approved USD cap when BENCH_ENV names a remote/paid embedder or reranker
#   INPUT_USD=...      optional per-1M-token input price override for compare.md USD accounting
#   CACHED_USD=...     optional per-1M-token cached input price override (defaults to INPUT_USD)
#   OUTPUT_USD=...     optional per-1M-token output price override
#   SCREEN=1           run screen-v1 first and stop early if rejected before full-corpus evaluation (ADR 0003)
#   SCREEN_PAID_CAP=.. required user-approved USD cap for metered SCREEN=1 LLM runs (MODE=reflect|all, non-codex)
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
BASE=run2; BASE_URL=""; API_KEY_VAR=""; API_KEY_TARGET=""; EXTRA_BODY=""
RECALL_BUDGET=mid; RECALL_MAX_TOKENS=16000; BENCH_ENV=""; RECALL_PAID_CAP="${RECALL_PAID_CAP:-}"
. "$CONF"
if [ "$MODE" = recall ]; then
  MODEL=${MODEL:-none}
  # Spend gate: remote/paid embedders or rerankers require an explicit user-approved cap (DESIGN §11).
  remote_provider=$(printf '%s\n' "$BENCH_ENV" | grep -E '^HINDSIGHT_API_(EMBEDDINGS|RERANKER)_PROVIDER=' | cut -d= -f2 | grep -Ev '^(local|tei|rrf|none|)$' || true)
  if [ -n "$remote_provider" ] && [ -z "$RECALL_PAID_CAP" ]; then
    echo "$CONF: remote/paid embedder or reranker provider ($remote_provider) requires an approved spend cap."
    echo "Show an estimate and set RECALL_PAID_CAP=<usd> in the environment after maintainer approval."
    exit 2
  fi
else
  [ -n "${MODEL:-}" ] || { echo "$CONF: MODEL is required for MODE=$MODE"; exit 2; }
  [ -n "${PROVIDER:-}" ] || { echo "$CONF: PROVIDER is required for MODE=$MODE"; exit 2; }
  # base.env may point every role at one endpoint (e.g. the Codex proxy), so any other provider must name its own.
  [ "$PROVIDER" = openai-codex ] || [ -n "$BASE_URL" ] || { echo "$CONF: BASE_URL is required for provider $PROVIDER"; exit 2; }
fi
OUT=$D/score/challengers/$NAME
mkdir -p "$OUT"; cp "$CONF" "$OUT/challenger.conf"
if [ "$MODE" != recall ] && [ "${SCREEN:-0}" = 1 ] && [ "$PROVIDER" != openai-codex ]; then
  if [ -z "${SCREEN_PAID_CAP:-}" ]; then
    echo "$CONF: SCREEN=1 on metered provider ($PROVIDER) is a paid step."
    (cd "$HERE" && uv run python -u -m memdrift.build screen-estimate --mode "$MODE" --challenger "$NAME") || true
    exit 2
  fi
  (cd "$HERE" && uv run python -u -m memdrift.build screen-estimate --mode "$MODE" --challenger "$NAME" --cap "$SCREEN_PAID_CAP")
fi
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
  if [ "$MODE" = recall ] && [ -n "$API_KEY_VAR" ]; then
    [ -n "$API_KEY_TARGET" ] || { echo "$CONF: API_KEY_TARGET is required when API_KEY_VAR is set in MODE=recall"; exit 2; }
    echo "${API_KEY_TARGET}=${!API_KEY_VAR:?$API_KEY_VAR is not set}"
  fi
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
  if [ "$MODE" = recall ]; then
    for k in HINDSIGHT_API_LLM_PROVIDER HINDSIGHT_API_RETAIN_LLM_PROVIDER HINDSIGHT_API_CONSOLIDATION_LLM_PROVIDER HINDSIGHT_API_REFLECT_LLM_PROVIDER HINDSIGHT_API_MENTAL_MODEL_REFRESH_LLM_PROVIDER; do
      docker exec hindsight-bench printenv "$k" | grep -qx "none" \
        || { echo "bench is not zero-LLM isolated: $k != none"; exit 1; }
    done
  fi
}
cd "$HERE"
if [ "$MODE" = recall ]; then
  python3 - "$D/score/corpus-v1/live.json" "$D/score/baseline-v1/$BASE/recall" "$BASE" "$HERE" <<'PY'
import json, sys
from pathlib import Path
live = json.loads(Path(sys.argv[1]).read_text())
rdir, base, here = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
missing = [b.split("::")[-1] for b in sorted(live) if not (rdir / f"recall-{b.split('::')[-1]}.json").exists()]
if missing:
    print(f"baseline recall incomplete at {rdir}/ (missing banks: {', '.join(missing)})")
    print("creating baseline recall data writes under baseline-v1/<BASE>/recall/ (run for run1 and run2 after maintainer approval):")
    print(f"  ROLE=RECALL WORKER=false VOL=hindsight-v1-{base}-recall-db {here}/bench/up.sh none && uv run python -u -m memdrift.build recall-only --base {base}")
    sys.exit(1)
PY
  CFG_HASH=$(printf '%s\n%s\n%s\n' "$RECALL_BUDGET" "$RECALL_MAX_TOKENS" "$BENCH_ENV" | sha256sum | cut -c1-8)
  start "hindsight-chal-$NAME-recall-$CFG_HASH-db"
  if [ "${SCREEN:-0}" = 1 ]; then
    uv run python -u -m memdrift.build recall-only --challenger "$NAME" --base "$BASE" \
      --recall-budget "$RECALL_BUDGET" --recall-max-tokens "$RECALL_MAX_TOKENS" --recall-config-hash "$CFG_HASH" --screen
    uv run python -u -m memdrift.build screen-check --challenger "$NAME"
  fi
  uv run python -u -m memdrift.build recall-only --challenger "$NAME" --base "$BASE" \
    --recall-budget "$RECALL_BUDGET" --recall-max-tokens "$RECALL_MAX_TOKENS" --recall-config-hash "$CFG_HASH"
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
  if [ "${SCREEN:-0}" = 1 ]; then
    uv run python -u -m memdrift.build reflect-only --challenger "$NAME" --base "$BASE" --screen
    serrs=$(python3 - "$OUT/screen-v1" <<'PY'
import json, sys
from pathlib import Path
e = sum(bool(a.get("error") or not (a.get("answer") or "").strip())
        for f in Path(sys.argv[1]).glob("run*/reflect-*.json")
        for a in json.loads(f.read_text()).get("answers", []))
print(e)
PY
    )
    if [ "$serrs" != 0 ] && [ "${ALLOW_FAILED:-0}" != 1 ]; then
      echo "screen-v1 failed_answer_gate: $serrs failed/empty answer(s) — rejecting before scoring (set ALLOW_FAILED=1 to override)"
      exit 3
    fi
    uv run python -u -m memdrift.build score --challenger "$NAME" --screen
    uv run python -u -m memdrift.build screen-check --challenger "$NAME"
  fi
  uv run python -u -m memdrift.build reflect-only --challenger "$NAME" --base "$BASE"
else
  [ ${#RUNS[@]} -gt 0 ] || RUNS=(run1)
  if [ "${SCREEN:-0}" = 1 ]; then
    if [ ! -d "$D/score/baseline-v1/screen-v1/${RUNS[0]}" ] \
       || ! compgen -G "$D/score/score-v1/screen-v1/*/labels/claude/${RUNS[0]}/facts/*.json" >/dev/null; then
      echo "MODE=all SCREEN=1 requires a scored subset baseline under $D/score/baseline-v1/screen-v1/${RUNS[0]} (and score-v1/screen-v1/) before running paid replay."
      echo "Create it after maintainer approval: uv run python -u -m memdrift.build replay --run ${RUNS[0]} --screen --allow-baseline-screen (add --cap <usd> unless base.env is openai-codex only), then score --screen --allow-baseline-screen."
      exit 1
    fi
    start "hindsight-chal-$NAME-screen-v1-db"
    uv run python -u -m memdrift.build replay --challenger "$NAME" --run "${RUNS[0]}" --screen
    serrs=$(python3 - "$OUT/screen-v1" <<'PY'
import json, sys
from pathlib import Path
e = sum(bool(a.get("error") or not (a.get("answer") or "").strip())
        for f in Path(sys.argv[1]).glob("run*/reflect-*.json")
        for a in json.loads(f.read_text()).get("answers", []))
print(e)
PY
    )
    if [ "$serrs" != 0 ] && [ "${ALLOW_FAILED:-0}" != 1 ]; then
      echo "screen-v1 failed_answer_gate: $serrs failed/empty answer(s) — rejecting before scoring (set ALLOW_FAILED=1 to override)"
      exit 3
    fi
    uv run python -u -m memdrift.build score --challenger "$NAME" --screen
    uv run python -u -m memdrift.build screen-check --challenger "$NAME"
  fi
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

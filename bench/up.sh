#!/bin/bash
# up.sh MODEL — (re)create the throwaway bench container (hindsight-bench, port 127.0.0.1:18888).
# It never touches any other container or volume.
#   ROLE=REFLECT (default)  reflect + page refresh run on MODEL
#   ROLE=RETAIN             retain extraction runs on MODEL
#   ROLE=CONSOLIDATION      consolidation runs on MODEL
#   ROLE=RECALL             zero-LLM recall isolation (HINDSIGHT_API_LLM_PROVIDER=none)
#   ROLE=ALL                every role runs on MODEL (full replay)
#   WORKER=true             turn the worker on (consolidation); default off
#   VOL=name                database volume (default memdrift-db)
#   EXTRA_ENV="K=V"         one more env var; EXTRA_ENV_FILE=path, more env vars from a file
#   HINDSIGHT_IMAGE=...     server image (default ghcr.io/vectorize-io/hindsight:1.3.1)
#   CODEX_AUTH=dir          Codex login dir for the openai-codex provider (default $MEMDRIFT_HOME/codex-auth if present)
# Settings shared by every run come from $MEMDRIFT_HOME/base.env (start from bench/base.env.example).
set -eu
D=${MEMDRIFT_HOME:-~/.local/state/memdrift}
IMAGE=${HINDSIGHT_IMAGE:-ghcr.io/vectorize-io/hindsight:1.3.1}
MODEL=$1
ROLE=${ROLE:-REFLECT}; VOL=${VOL:-memdrift-db}; WORKER=${WORKER:-false}
case "$ROLE" in
  REFLECT) ROLES="REFLECT MENTAL_MODEL_REFRESH" ;;
  RETAIN) ROLES="RETAIN" ;;
  CONSOLIDATION) ROLES="CONSOLIDATION" ;;
  RECALL) ROLES="" ;;
  ALL) ROLES="RETAIN CONSOLIDATION REFLECT MENTAL_MODEL_REFRESH" ;;
  *) echo "ROLE: REFLECT|RETAIN|CONSOLIDATION|RECALL|ALL"; exit 2 ;;
esac
ENVS=()
for r in $ROLES; do ENVS+=(-e "HINDSIGHT_API_${r}_LLM_MODEL=$MODEL"); done
[ "$ROLE" = ALL ] && ENVS+=(-e "HINDSIGHT_API_LLM_MODEL=$MODEL")
if [ "$ROLE" = RECALL ]; then
  ENVS+=(-e "HINDSIGHT_API_LLM_PROVIDER=none" -e "HINDSIGHT_API_LLM_MODEL=none")
  for r in RETAIN CONSOLIDATION REFLECT MENTAL_MODEL_REFRESH; do
    ENVS+=(-e "HINDSIGHT_API_${r}_LLM_PROVIDER=none" -e "HINDSIGHT_API_${r}_LLM_MODEL=none")
  done
fi
CMD="exec /app/start-all.sh"
[ -d "$D/codex-auth" ] && CODEX_AUTH=${CODEX_AUTH:-$D/codex-auth}
docker rm -f hindsight-bench >/dev/null 2>&1 || true
docker run -d --name hindsight-bench --shm-size 1g --stop-timeout 75 \
  --add-host host.docker.internal:host-gateway \
  --env-file "$D/base.env" "${ENVS[@]}" -e HINDSIGHT_API_WORKER_ENABLED="$WORKER" \
  ${EXTRA_ENV:+-e "$EXTRA_ENV"} ${EXTRA_ENV_FILE:+--env-file "$EXTRA_ENV_FILE"} \
  -p 127.0.0.1:18888:8888 \
  -v "$VOL":/home/hindsight/.pg0 \
  ${CODEX_AUTH:+-v "$CODEX_AUTH":/home/hindsight/codex-auth} \
  "$IMAGE" sh -c "$CMD" >/dev/null
for _ in $(seq 1 720); do
  curl -sf localhost:18888/health >/dev/null 2>&1 && break
  docker ps -q -f name=hindsight-bench -f status=running | grep -q . || { docker logs --tail 30 hindsight-bench; exit 1; }
  sleep 5
done
curl -sf localhost:18888/health >/dev/null || { echo "not healthy"; exit 1; }
ok=$(docker logs hindsight-bench 2>&1 | grep -c "Codex LLM verified" || true)
echo "bench up: $(curl -s localhost:18888/version | python3 -c 'import json,sys;print(json.load(sys.stdin)["api_version"])') ROLE=$ROLE model=$MODEL worker=$WORKER codex-verified=$ok"

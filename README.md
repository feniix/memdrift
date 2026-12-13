# memdrift

Measures how well a [Hindsight](https://github.com/vectorize-io/hindsight) memory server keeps up
with your projects, and whether a configuration change (a model, a provider, a reranker, a
setting) makes it better or worse.

**Guide:** https://feniix.github.io/memdrift/ · **For agents:** [llms.txt](https://feniix.github.io/memdrift/llms.txt)

Most memory benchmarks ask about facts that never change. memdrift is built from **real change
histories** (a ticket opened then closed, a cap changed from 300 to 100, a model swapped), so it
also catches the failures that matter for coding agents: memory that keeps asserting an outdated
state, misses a change, or merges two states into one.

## How it works

1. **Corpus.** It samples documents from your own Hindsight banks, mines the subjects whose state
   changes across them, and writes a reference (gold facts, questions with answer nuggets, and
   probe documents that change a known state). LLM drafters write, a second model reviews, and a
   small human spot check calibrates the judges.
2. **Baseline.** It replays the corpus in date order into a throwaway Hindsight container, twice,
   and archives `retain`, `consolidation`, `refresh`, and `reflect` outputs plus `/llm-requests`
   trace summaries (`recall` runs zero-LLM against the archived consolidated snapshots).
3. **Scoring.** An LLM judge labels every unit with the frozen `stage-labels-v2` rubric (the
   versioned `stage-labels-v3` 3-tier `Code → Jev → ClaudeJudge` cascade is currently **pilot-only**
   via `pilot-v3`, pending an approved pilot before wiring into `score`), while `recall` is scored
   deterministically with `pytrec_eval`-aligned IR metrics. Two baseline runs give the **noise
   floor**, the smallest difference the benchmark can detect.
4. **Challengers.** A challenger is one config file. `challenge.sh NAME` runs it against the
   archived baseline (`MODE=reflect` on a copy of baseline banks, `MODE=recall` zero-LLM on
   archived consolidated snapshots, or `MODE=all` end-to-end replay — optionally fronted by
   `SCREEN=1` `screen-v1` early stopping) and writes a paired comparison: permutation test, Holm
   correction, USD / quality-per-dollar, failure attribution, and the noise floor next to each
   measure.

The design is in [DESIGN.md](DESIGN.md), the terms in [GLOSSARY.md](GLOSSARY.md), and the
architectural decisions in [ADR 0001](docs/adr/0001-archived-baseline-isolated-stages.md),
[ADR 0002](docs/adr/0002-recall-stage-zero-llm-isolation.md), and
[ADR 0003](docs/adr/0003-low-cost-evaluation-architecture.md).

## Requirements

- Docker, [uv](https://docs.astral.sh/uv/), Python 3.12+
- A Hindsight server with the banks you want to sample (the **source**, read-only)
- Judges: the [Claude Code](https://claude.com/claude-code) CLI (`claude -p`), optionally a
  Gemini API key (`GEMINI_API_KEY`) for the corpus reference and a second judge, and optionally
  `TYPESAFE_API_KEY` for the `stage-labels-v3` pilot (`pilot-v3`)
- An LLM provider for the bench's Hindsight (any OpenAI-compatible endpoint, or a Codex login
  through `bench/codex_proxy.py`)

## Quickstart

```bash
export MEMDRIFT_HOME=~/.local/state/memdrift      # every output goes here, never in the repo
mkdir -p $MEMDRIFT_HOME
cp bench/base.env.example $MEMDRIFT_HOME/base.env  # then edit the provider and model
printf 'banks = ["coding-agent::my-app", "coding-agent::dotfiles"]\n' > $MEMDRIFT_HOME/config.toml
export MEMDRIFT_SOURCE_URL=http://localhost:8888   # the source Hindsight server

uv run pytest -q                                   # the library's tests
uv run python -m memdrift.build --help             # the corpus and scoring steps, in order
./replay.sh run1 && ./replay.sh run2               # two baseline replays (hours, not minutes)
uv run python -m memdrift.build score              # judge both runs
uv run python -m memdrift.build noise              # noise floor
```

Then test a configuration:

```bash
cat > challengers/my-model.conf <<'EOF'
MODE=reflect
MODEL=my-model
PROVIDER=openrouter
BASE_URL=https://openrouter.ai/api/v1
API_KEY_VAR=OPENROUTER_API_KEY
EOF
./challenge.sh my-model    # -> $MEMDRIFT_HOME/score/challengers/my-model/score/<rubric>/compare.md
```

`challengers/` has working examples (MiniMax, OpenRouter, extra request body for thinking modes).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MEMDRIFT_HOME` | `~/.local/state/memdrift` | All outputs, `base.env`, `config.toml` |
| `MEMDRIFT_BANKS` | `banks` in `config.toml` | Source banks, comma-separated |
| `MEMDRIFT_SOURCE_URL` | `http://localhost:8888` | Source Hindsight server |
| `HINDSIGHT_IMAGE` | `ghcr.io/vectorize-io/hindsight:1.3.1` | Bench server image |
| `BASELINE_MODEL` | `gpt-6.1-sol` | Model for the baseline replays |
| `MEMDRIFT_LIVE_BEFORE` | none | Corpus cut date; source pages created on or after it are left out |
| `CODEX_AUTH` | `$MEMDRIFT_HOME/codex-auth` if present | Codex login for the `openai-codex` provider |
| `SCREEN` / `SCREEN_PAID_CAP` | `0` / none | Set `SCREEN=1` on `challenge.sh` to run `screen-v1` early stopping first (`SCREEN_PAID_CAP` required for metered providers) |
| `RECALL_PAID_CAP` | none | Required USD cap on `challenge.sh` when `MODE=recall` uses a remote/paid embedder or reranker |

Optional model prices for `compare.md` USD accounting and `screen-estimate` can be placed in
`$MEMDRIFT_HOME/prices.toml` (or per-challenger `INPUT_USD` / `CACHED_USD` / `OUTPUT_USD` in
`challengers/NAME.conf`).

The bench runs as the container `hindsight-bench` on `127.0.0.1:18888`, with one Docker volume per
run, and never touches any other container.

## Modules

| Module | What it does |
|---|---|
| `build.py` | The pipeline: corpus, replay, labelling, scoring, noise floor, challengers. |
| `replay.py` | Date-ordered replay into the bench, with snapshots per stage; resumes and saves after every answer. |
| `judges.py` | `GeminiJudge` (Gemini API), `JevJudge` (TypeSafe System One direct API by default; OpenRouter explicit opt-in only), and `ClaudeJudge` (headless `claude -p` with hooks, tools, MCP servers and session persistence disabled, so judging never becomes memory). |
| `labels.py` | The frozen `stage-labels-v2` rubric and per-stage labelling. |
| `cascade.py` | Pilot-only `stage-labels-v3` 3-tier scoring cascade (`Code → Jev → ClaudeJudge`) and pilot agreement reporting (`score` wiring and PPI calibration deferred pending an approved pilot). |
| `screen.py` | Versioned `screen-v1` stratified selection and Holm-corrected early-stop evaluation. |
| `measures.py` | Per-unit measures, deterministic Recall IR metrics, retrieval-vs-reasoning attribution, and the paired challenger comparison. |
| `stats.py` | Wilson and Beta intervals, sign and paired permutation tests, cluster bootstrap, TOST, Holm, κ and π, prediction-powered mean. |
| `budget.py` | Cost estimate and append-only ledger; asks before crossing a spend cap. |
| `labelpage.py` | Local-only blind labelling page for the human spot check. |

## Example results

Reflect-only, 237 questions, paired against gpt-6.1-sol, Claude-judged:

| Model | Accuracy | Facts covered | Verdict |
|---|---|---|---|
| gpt-6.1-sol (baseline) | 0.869 | 0.714 | — |
| gpt-6.1-sol via OpenRouter | 0.886 | 0.714 | tie (host check) |
| MiniMax-M3.1-Flash via OpenRouter | 0.844 | 0.766 | tie; facts covered significantly better |
| MiniMax-M3.1-Flash (MiniMax subscription) | 0.806 | 0.697 | accuracy significantly worse |
| MiniMax-M3 | 0.789 | 0.681 | accuracy significantly worse |

## License

MIT

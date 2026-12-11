# Recall as an isolated fifth stage via zero-LLM bank export/import

`memdrift` promotes Hindsight's `recall` retrieval operation to a fifth **Stage** (`retain`,
`recall`, `consolidation`, `refresh`, `reflect`), isolated via Hindsight's `export_bank` /
`import_bank` API under `HINDSIGHT_API_LLM_PROVIDER=none` and scored deterministically against
each gold question's `supporting_documents`.

**Why.**
- `README.md` puts embedders and rerankers in scope, yet `GLOSSARY.md` previously modelled only
  the four LLM stages. Testing a reranker or embedder only through `reflect` confounds retrieval
  quality with LLM reasoning variance and pays for hundreds of LLM calls on every run.
- `export_bank` deliberately omits embeddings, so `import_bank` into a throwaway bench regenerates
  embeddings with the challenger's embedder over the exact same frozen facts and observations,
  with zero LLM calls (`HINDSIGHT_API_LLM_PROVIDER=none`). This matches the frozen-archive pattern
  used in `hindsight-system-evals`'s BEIR SciFact benchmark.
- Gold questions in `corpus-v1` already carry `supporting_documents`, so recall can be graded
  deterministically in code (collapsing returned facts onto their `document_id` at best rank)
  using `pytrec_eval`-aligned IR metrics: **primary** `nDCG@10` (within 3 points) and `Recall@10`
  (within 5 points); **secondary** `MRR`, `MAP@10`, `Hit@10`, `R-precision`, and
  `mean_documents_returned` (guarding against token-budget starvation).

## Considered options

- **Copy the baseline DB volume directly (like `MODE=reflect`).** Works for reranker-only changes
  where stored embeddings are reused, but cannot test a new embedder without re-embedding, and
  couples the snapshot format to a specific pg0 volume layout.
- **Keep `recall` inside `reflect` and `refresh`.** Simpler stage list, but hides retrieval
  regressions behind LLM reasoning noise and makes embedder/reranker comparisons slow and metered.

## Consequences

- Baseline archives now include per-bank `export_bank` zip archives alongside the DB volumes so
  any embedder or reranker configuration can be tested in isolation at zero LLM cost.
- Code and reports must distinguish **Recall** (the Hindsight retrieval stage) from **Nugget
  recall** (the evaluation measure currently keyed `"recall"` in `build.py` and `labels.py` for
  consolidation observations).
- As with ADR 0001, an isolated `recall` run does not measure downstream interactions with
  `reflect`; configurations that change both retrieval and reasoning still get an end-to-end trace.

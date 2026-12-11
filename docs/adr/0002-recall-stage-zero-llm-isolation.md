# Recall as an isolated fifth stage via zero-LLM bank export/import

Settled on 2026-12-10. `memdrift` promotes Hindsight's `recall` retrieval operation to a fifth
**Stage** (`retain`, `recall`, `consolidation`, `refresh`, `reflect`), isolated via Hindsight's
`export_bank` / `import_bank` API under `HINDSIGHT_API_LLM_PROVIDER=none` and scored
deterministically against each answerable question's `supporting_documents` (`DESIGN.md`,
2026-12-10 revision §1).

**Why.**
- `README.md` puts embedders and rerankers in scope, yet `GLOSSARY.md` previously modelled only
  the four LLM stages. Testing a reranker or embedder only through `reflect` confounds retrieval
  quality with LLM reasoning variance and pays for hundreds of LLM calls on every run.
- Verified in Hindsight `v1.3.1`: `export_bank` omits derived columns (`embedding`,
  `search_vector`; `hindsight_api/engine/transfer/export.py:133, 819`), so `import_bank` into a
  throwaway bench regenerates embeddings with the challenger's embedder over the exact same frozen
  facts and observations. `HINDSIGHT_API_LLM_PROVIDER=none` is supported in `v1.3.1`
  (`hindsight_api/config.py:5010`, `provider_auth.py:28`), forcing chunks-only mode and zero LLM
  calls.
- Answerable questions in `corpus-v1` (187 of 237; the 50 unanswerable questions have empty
  `supporting_documents` and are excluded) already carry `supporting_documents`, so primary IR
  metrics can be computed deterministically in code on facts only (`world` + `experience`, 1:1
  `document_id` mapping), with observation-inclusive recall reported as a secondary diagnostic.

## Considered options

- **Copy the baseline DB volume directly (like `MODE=reflect`).** Works for reranker-only changes
  where stored embeddings are reused, but cannot test a new embedder without re-embedding, and
  couples the snapshot format to a specific pg0 volume layout.
- **Keep `recall` inside `reflect` and `refresh`.** Simpler stage list, but hides retrieval
  regressions behind LLM reasoning noise and makes embedder/reranker comparisons slow and metered.
- **Score observations together with facts in primary IR metrics.** Observations merge facts from
  multiple documents and have no single `document_id`, blurring document-level rank cutoffs.

## Consequences

- Baseline archives gain per-bank `export_bank` zip archives alongside DB volumes so any embedder
  or reranker configuration can be tested in isolation at zero LLM cost.
- `build.py` currently uses `"recall"` as the on-disk key and directory (`run/recall/*.json`) for
  consolidation nugget-recall labels. Step 2 renames that key to `nugget_recall` (and migrates
  existing `baseline-v1` directories under `$MEMDRIFT_HOME/score/` after user approval) so
  `run/recall/` belongs exclusively to the Recall stage.
- As with ADR 0001, an isolated `recall` run does not measure downstream interactions with
  `reflect`; configurations that change both retrieval and reasoning still get an end-to-end run.

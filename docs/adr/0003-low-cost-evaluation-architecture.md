# Low-cost evaluation architecture: tiered screens, 3-tier scoring cascade, and length-bounded corpora

To minimize pay-as-you-go token spend across all three cost sinks — metered challenger replays
(~70M input tokens per full `corpus-v1` run), LLM judging (~$400–800 on Gemini API or ~8 hours
against Claude subscription limits), and corpus reference building (~$120 on `corpus-v1`) —
`memdrift` adopts three linked changes:

1. **Tiered `Screen` → `Full` challenger runs with early stopping.** Every corpus version defines
   a fixed, stratified **Screen** (~25–40 documents / ~60 questions). Challengers run on the
   Screen first; a configuration that clearly fails primary margins on the Screen stops early
   without paying for a full replay. A Screen can only reject, never recommend on its own.
2. **3-tier scoring cascade, PPI-calibrated.** Labels are assigned by the cheapest accurate tier:
   (1) deterministic code (`recall` IR metrics, identifier matching, evidence-quote verification),
   (2) a calibrated System One classifier (TypeSafe Jev) for high-agreement binary/enum labels
   (`support`, `standalone`, `in_mission`, `outdated`, `trap`), and (3) escalation to `ClaudeJudge`
   (subscription) on low-confidence items and complex labels (nugget matching, claim splitting).
   Prediction-powered inference (`stats.ppi_mean`) calibrates cascade estimates against the
   gold/human sample so surrogate bias cannot distort intervals.
3. **Length-bounded documents and subscription-first writers for `corpus-v2`.** Statistical power
   depends on the number of paired documents `n`, not megabytes of text; a handful of 400k–823k
   character transcripts drove most of `corpus-v1`'s replay and reference spend. `corpus-v2` caps
   and excerpts long transcripts (~30k–60k characters around change-history spans) and uses
   subscription-first reference writers (Claude + Codex, or one cheap flash model + Claude),
   targeting <$10 (or $0) pay-as-you-go API spend.

## Considered options

- **Keep full transcripts and single-tier LLM judging.** Simpler pipeline, but makes full replays
  of metered challengers (OpenRouter/API) prohibitively expensive and blocks frequent iteration on
  `retain` and `consolidation` configurations.
- **Use a System One classifier for every label without escalation or PPI.** Cheapest and fastest,
  but uncalibrated on multi-nugget matching and claim attribution where reasoning models still
  outperform classifiers.
- **Replace `corpus-v1` immediately with a tiny corpus.** Cuts cost, but shrinks `n` and loses
  statistical power on noisy answer measures (currently ~6 points detectable at `n = 237`).

## Consequences

- A Screen pass is never sufficient to recommend a configuration; full-corpus paired comparison
  with Holm correction remains the only path to a recommendation.
- Jev cascade confidence thresholds must be calibrated against the frozen pilot/human spot check,
  and PPI intervals widen automatically if too few items are escalated or spot-checked.
- `corpus-v2` length bounds improve cost by 5–10× at equal `n`, but results on `corpus-v2` are
  not directly comparable to `corpus-v1` (per corpus versioning).
- Every challenger report computes exact USD cost and quality-per-dollar from Hindsight's
  `/llm-requests` traces so "cheaper at equal quality" is evaluated as a first-class declared gain.

# Low-cost evaluation architecture: tiered screens, 3-tier scoring cascade, and length-bounded corpora

Settled on 2026-12-10. To minimize pay-as-you-go token spend across challenger replays (~70M input
tokens per full-corpus `corpus-v1` replay), LLM judging (~$400–800 on Gemini API or ~8 hours
against Claude subscription limits), and corpus reference building (~$120 on `corpus-v1`),
`memdrift` adopts three linked choices (`DESIGN.md`, 2026-12-10 revision §3):

1. **Tiered `Screen` → full-corpus challenger execution with statistical early stopping.** Every
   corpus version defines a versioned, stratified **Screen** (`screen-v1`). Challengers run on the
   Screen first and stop early only when a Holm-corrected one-sided paired test across the screened
   primary measures (`p < 0.05`) shows the configuration is worse than a primary margin, when it
   fails a deterministic Recall gate, or when it trips the failed-answer gate (`> 0` failed or
   empty answers after retry unless `ALLOW_FAILED=1`). A Screen can only reject, never recommend
   on its own.
2. **Versioned 3-tier scoring cascade (`stage-labels-v3`), PPI-calibrated.** Rather than mutating
   the frozen `stage-labels-v2` rubric, the cascade ships as a new rubric version requiring its own
   pilot and agreement check against `stage-labels-v2` (`DESIGN.md` §7): deterministic code first,
   then a System One classifier (TypeSafe Jev) for high-agreement binary/enum labels, escalating
   low-confidence items and complex labels to `ClaudeJudge` (subscription), calibrated with
   `stats.ppi_mean`.
3. **Length-bounded documents and subscription-first writers for `corpus-v2`.** Statistical power
   depends on the number of paired documents `n`, not megabytes of text; a handful of 400k–823k
   character transcripts drove most of `corpus-v1`'s replay and reference spend. `corpus-v2` caps
   and excerpts long transcripts around change-history spans and uses subscription-first reference
   writers.

Every paid step introduced here (Jev cascade calls, metered replays, `corpus-v2` writers) follows
`memdrift`'s standing spend rule: show a cost estimate and obtain a user-approved spending cap
before running (`DESIGN.md` §11).

## Considered options

- **Keep full transcripts and single-tier LLM judging.** Simpler pipeline, but makes full-corpus
  replays of metered challengers (OpenRouter/API) prohibitively expensive and blocks frequent
  iteration on `retain` and `consolidation` configurations.
- **Use a System One classifier for every label without escalation or PPI.** Cheapest and fastest,
  but uncalibrated on multi-nugget matching and claim attribution where reasoning models still
  outperform classifiers.
- **Replace `corpus-v1` immediately with a tiny corpus.** Cuts cost, but shrinks `n` and loses
  statistical power on noisy answer measures (currently ~6 points detectable at `n = 237`).

## Consequences

- A Screen pass is never sufficient to recommend a configuration; full-corpus paired comparison
  with Holm correction remains the only path to a recommendation.
- `stage-labels-v2` stays frozen and Claude-only for existing `corpus-v1` comparisons; `stage-labels-v3`
  cannot replace it until its pilot confirms agreement and calibrates Jev escalation thresholds.
  PPI intervals widen automatically if too few items are escalated or spot-checked.
- `corpus-v2` length bounds cut token volume 5–10× at equal `n`, but `corpus-v2` scores are not
  directly comparable to `corpus-v1` scores (per corpus versioning).
- Every challenger report computes exact USD cost from Hindsight's `/llm-requests` traces so token
  cost or quality-per-dollar can be declared as the pre-run gain (`DESIGN.md` §1).

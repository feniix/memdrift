# Memory scoring framework: design (2026-12-06)

A framework for scoring how a **configuration** changes Hindsight's memory quality, and for
recommending whether to switch. It replaces the 1.3.1 tools (`score131.py`, `factscore131.py`,
`retain-bench/factscore.py`, and the `compare.py --pairs/--verdicts` flow). Those are frozen so
earlier results stay reproducible.

Read with:
- `GLOSSARY.md` (repo root): every term used here is defined there.
- `bench/v131/RESEARCH.md`: full citations, each checked at its primary source.
- `docs/adr/0001-archived-baseline-isolated-stages.md`: why the baseline is archived and stages
  are tested in isolation.
- `docs/adr/0002-recall-stage-zero-llm-isolation.md`: why `recall` is a fifth stage isolated via
  zero-LLM `export_bank`/`import_bank` and scored with deterministic IR metrics.
- `docs/adr/0003-low-cost-evaluation-architecture.md`: tiered `screen` → `full` runs, 3-tier
  scoring cascade (Code → Jev → ClaudeJudge + PPI), and `corpus-v2` cost bounds.

The decisions below were settled with the maintainer on 2026-12-06.

---

## 1. Purpose and the recommendation rule

**Scope.** Any configuration that can change memory quality:
- the model per stage;
- the Hindsight version;
- the retain mission or extraction mode;
- reasoning effort;
- prompts.

Monitoring production banks is out of scope.

**The framework recommends, with its evidence; the maintainer decides.** A challenger is
recommended only if both hold:

1. **No worse on every primary measure** of every stage it changes. That is, the lower bound of its
   interval for the difference against the baseline sits within the margin:

   | Stage | Primary measures and margins |
   |---|---|
   | Retain | vital recall within 5 points; precision within 2 points |
   | Consolidation | outdated-claim rate at most 2 points worse; nugget recall within 5 points |
   | Refresh (knowledge pages) | outdated-claim rate at most 2 points worse; nugget recall within 5 points |
   | Reflect | outdated-claim rate at most 2 points worse; nugget recall within 5 points |
   | Gold Q&A | strict accuracy within 5 points |

2. **Better on a gain declared before the run.** The gain can be speed (with an interval), token
   cost, or a quality measure. Declaring it first stops the result being rationalised afterwards.

Anything else is reported but does not change the recommendation:
- secondary measures;
- pairwise verdicts;
- the end-to-end run.

The report shows each of these next to the recommendation.

---

## 2. What was wrong with the old scoring

| Problem | Fix here |
|---|---|
| One overall pairwise verdict, one judge, one A/B order; length unmeasured while the winner was the longer writer | Measures are per claim and per nugget. Pairwise is secondary, judged in both orders, with length controls (§6) |
| "Tie" read as "equal" with less than 25% power | Margins are set before the run. Equivalence (TOST) is tested; otherwise the report says "not distinguishable at this n" |
| Key items written and graded by the same model, never audited | The reference comes from 3 independent writers and is audited by the maintainer (§4) |
| Ad hoc labels (`relevant`, `chatter`, 0–2 `standalone`) | Labels defined in published work: FActScore support, Choi's decontextualisation, nugget assignment |
| Changes over time invisible: a fact superseded later scored "supported" | Change histories, outdated claims, untimed state, missed change (§5) |
| No human labels | The maintainer labels a set as a sanity check, and prediction-powered correction is applied (§8) |
| 24 documents, each retained alone | About 100 documents, replayed in date order (§3) |

---

## 3. Corpus

The corpus is a **versioned** unit (`corpus-v1`, …). Results are only compared within one corpus
version. The 1.3.1 corpus (24 documents) is not carried over.

| Part | Size | Construction |
|---|---|---|
| Documents | ~100 | From project-a, project-b, project-c, dotfiles and website. Stratified across document types (conversation, chat, gitlog, survey, shaped) and across banks. |
| Change histories | ~40 | An LLM scans the five banks and proposes ~60 subjects whose state changes across documents: a ticket opened then closed, cap 300→100, provider openai-codex→chatgpt→openai-codex. The maintainer confirms ~40, with each state and the document that set it. Mostly from project-a, project-b and project-c. *Corpus v1 (2026-12-07):* to save time the maintainer accepted Claude's second opinion (confirm / edit / reject, `review-changes`) for the histories they did not label themselves: 3 maintainer-confirmed, 65 Claude-confirmed. Each history records `confirmed_by`; results report the two groups separately where it matters. |
| Probes | ~30 | Synthetic follow-up documents, written LongMemEval-style: the change is mentioned **indirectly**, then edited by the maintainer. Each probe varies one factor: explicit vs implicit, 1 vs 3 changes, near vs far apart. They are confined to bench banks, marked as synthetic, scored separately, and **never pooled** with change histories. |
| Gold questions | ~100 kept | Gemini and Claude draft ~200 from the reference. The mix: ~30% across several documents (checked that no single document answers them), ~25% exact identifier, ~25% current state from change histories, ~20% unanswerable look-alikes. Each comes with its answer nuggets and supporting documents. The maintainer approves ~120. A question is kept only if some current configuration misses it at least once. |
| Reflect / page queries | ~60 | Drafted the same way, spread across question types. Knowledge-page questions reuse production's page questions. |

Every question is written from the documents before any configuration's output is seen.

**Replay.** Every run starts from a fresh bench bank for each configuration. It retains the
documents (and probes, in their own banks) in original date order, with each document's original
date as its timestamp. Consolidation and refresh run as in production. Only this order lets
consolidation see a later document reverse an earlier one.

---

## 4. Reference

Built once per corpus version, before any output is seen, and frozen.

**Nuggets** per document and per question:

| Field | Meaning | Source |
|---|---|---|
| `text` | one self-contained unit of information, at most 40 words, naming its subject | Choi (decontextualisation) |
| `importance` | vital or okay | Voorhees 2003; TREC RAG nugget evaluation |
| `weight` | how many of the 3 writers produced it (1–3) | Pyramid |
| `identifiers` | the exact strings it must carry: SHA, PR or ticket number, env var, value, path | scored by code |
| `superseded_by` | for a state that a later document changes: the nugget that replaced it | change histories; FreshQA; HaluMem updating |
| `changeable` | true if it states a condition that can change (open, not implemented, a setting's value) | needed for untimed state |

**How nuggets are built:**
1. **Three independent writers.** Gemini at high effort, Claude (headless) and a second Gemini
   sample each write the nugget list without seeing any output.
2. **Merge.** An LLM merges equivalent nuggets. Weight is the number of writers that produced it.
   *Corpus v1 (2026-12-07):* the Gemini writers and the merger are **gemini-4-hydrogen** (high
   thinking; merge at medium), not gemini-4-neon. On a two-document test it covered 40 of 41 of
   neon-high's vital nuggets with clean merges, at about 40% of neon's cost (full run about $80
   against about $190). gemini-3.8-flash was cheaper but missed more and left duplicate nuggets,
   which distort weights. Documents over 60k characters are written and merged in windows.
3. **Identifiers** are extracted by regex and confirmed in the merge.
4. **Audit.** The maintainer audits the nuggets in two short passes, so no one reads a 400k-character
   transcript: **precision** on a random sample of 150 nuggets (allocated to banks by size), each shown
   beside the passage it most likely came from, answered with one keypress (correct / importance
   wrong / vague / not what the document says / can't tell); and **recall** on 8 short documents
   (under 10k characters) read in full against their nugget list. Error rates are reported with 95%
   Wilson intervals (`audit-report`); about +/-7 points at n = 150. Corrections go into the reference.
   *(Corpus v1, 2026-12-07: replaced the original whole-document audit of ~30 documents, which
   included transcripts of up to 426k characters with 155 nuggets.)*

**Each question also carries:**
- answer nuggets;
- supporting documents;
- an outdated list: superseded states that must not be presented as current;
- a type: single-doc, multi-doc, identifier, current-state, temporal, or unanswerable.

---

## 5. Measures by stage

### 5.1 Retain → facts

**Labels per fact:**

| Label | Values | Source |
|---|---|---|
| `support` | supported, contradicted, unsupported | FActScore |
| `missed_change` | yes/no: the fact reports an earlier state as the outcome when the same document later records a different one | — |
| `untimed_state` | yes/no: a changeable condition stored as timeless, without when it happened. Being dated by when Hindsight learned it doesn't count | — |
| `standalone` | feasible or infeasible: can it be understood without the document? | Choi |
| `in_mission` | yes/no: the retain mission asks for this kind of information | — |
| `matches` | the nuggets it covers, each as full or partial | AutoNuggetizer assignment |

A fact that a *later* document supersedes is **not** an error. Retain never saw that document,
so a dated record of an earlier state is correct history. Redundancy is decided by code: embedding
similarity above a calibrated threshold, plus the same matched nuggets.

**Measures:**

| Measure | Definition |
|---|---|
| **Vital recall** (primary) | vital nuggets covered / vital nuggets; a partial match counts 0.5 |
| **Precision** (primary) | supported facts / facts |
| Weighted recall | covered nugget weight / total weight (Pyramid) |
| Identifier recall | reference identifiers that appear verbatim in some fact (code) |
| Hallucination rate | (contradicted + unsupported) / facts |
| Missed-change rate, untimed-state rate | per fact |
| Standalone rate, duplication | per fact |
| F1@K | SAFE; K = vital nuggets in the document |
| Facts per document, words per fact | length covariates, descriptive only |

### 5.2 Consolidation → observations

Each observation is split into **claims**. Each claim is checked against the facts the observation
cites (attribution) and against the change histories.

| Measure | Definition |
|---|---|
| **Outdated-claim rate** (primary) | claims that present a superseded state as current, given that the bank held the newer fact. "Previously X, now Y" is correct, as Hindsight's consolidation intends |
| **Nugget recall** (primary) | vital nuggets present in some observation |
| Attribution precision | claims supported by the cited facts / claims |
| Update outcome per change history | correct / hallucinated / omitted (HaluMem updating) |
| Wrong merges | observations that join two different subjects (LLM label, human-checked) |

### 5.3 Refresh → knowledge pages, and reflect → answers

| Measure | Definition |
|---|---|
| **Outdated-claim rate** (primary) | per answer: does any claim present an item on the question's outdated list as current? (FreshQA strict) |
| **Nugget recall** (primary) | vital and weighted, against the question's answer nuggets (TREC RAG) |
| Grounded precision | claims supported by that answer's own sources / claims |
| Identifier recall | by code |
| Requested-parts coverage | knowledge pages: what is being built, why, and current state, as the page question asks |
| Information density | vital nuggets per 100 words |

### 5.4 Gold Q&A

- **Grading:** correct / incorrect / not attempted (SimpleQA).
- **Accuracy:** relaxed and **strict** (primary; strict fails any outdated claim).
- **Abstention:** recall on unanswerable questions, and the false-abstention rate on answerable
  ones.
- **By type:** accuracy per question type.
- **Identifiers:** identifier questions are graded by exact match, in code.

### 5.5 Pairwise (secondary; knowledge pages and reflect only)

- Judged in **both orders**, each by a fresh call. A side wins only if it wins both orders;
  otherwise the pair is a tie.
- **Evidence first:** the judge lists differences before giving verdicts.
- One verdict each for correctness, current state, identifiers and concision, plus an overall
  verdict.
- Padding and trimming checks, and a length-controlled win rate (§6).

### 5.6 Probes

Probes are scored with the consolidation and answer measures above, **reported per factor**
(explicit vs implicit, number of changes, distance), never pooled with change histories. If
configurations do well on probes but badly on change histories, the probes are too easy and are
revised.

---

## 6. Length

The 1.3.1 winner writes more, so length is treated by a rule fixed in advance:

1. Lengths are logged for every output: words, facts or claims, and vital nuggets covered.
2. Pairwise win rate is reported raw and length-controlled (Dubois):
   `logit P(challenger wins) = θ + φ·tanh(Δlen/σ) + u_doc`, evaluated at Δlen = 0.
3. **Padding check:** on 20 pairs, the loser is padded with restatements of its own content and
   re-judged; it should not start winning. **Trimming check:** on 20 pairs, the winner is trimmed
   of chatter (identifiers kept) and re-judged.
4. **Reading the results:**

   | Advantage survives… | Reading |
   |---|---|
   | length control | quality |
   | not the pairwise verdict, but vital recall at equal precision | the extra length is information (Hu et al.) |
   | neither | verbosity |

---

## 7. Judges

| Judge | Role |
|---|---|
| Gemini 4 Neon, medium thinking (Gemini API) | labels every item |
| Claude (headless `claude -p`) | independently re-labels a random 10%, plus every label whose quoted evidence fails the code check |
| code | identifiers, redundancy, counts, lengths, evidence check |

**Escalation.** If Gemini–Claude agreement on a label falls below κ 0.8, that label is re-run with
both judges on every item. Disagreements go to a third call that sees both rationales, and a sample
of those goes to the maintainer.

**Prompt rules:**
- One label set per call, with a schema; string enums only.
- The judge writes its rationale before its labels.
- Every label quotes its evidence span. Code checks that the span exists in the source; a quote
  that doesn't exist makes the label "unsupported" and sends it to Claude.
- No configuration names. No other output, except in pairwise.
- Supersession is read from the reference's links. The judge does not infer it.
- **Frozen rubric.** A 6-document, 6-query pilot runs on every stage. Every disagreement is read
  and the rubric is revised once, then frozen. Its content hash is stored with every label, and a
  changed rubric means a new version and a new pilot.

**Reliability, reported at the top of every report:**
- repeat stability (5% of calls re-run);
- Gemini–Claude κ per label;
- pairwise position consistency;
- padding and trimming results;
- evidence-check failure rate;
- κ against the maintainer.

---

## 8. Human check

There is one rater, the maintainer. The results are reported as a **sanity check, not a validation**;
the alt-test needs 3 raters. Labelling happens on a **local-only** blind page: static HTML served
from localhost, labels saved as JSON beside the evaluation's outputs, no configuration names, items
shuffled.

| Set | n |
|---|---|
| Fact labels | 100 |
| Nugget assignments | 60 |
| Pairwise verdicts (order-inconsistent first) | 60 |
| Gold grades | 50 |
| Nugget audit | ~30 documents |
| Change histories, probes, gold questions, queries | approval passes (§3) |

**Statistics:**
- κ and raw agreement, with bootstrap intervals.
- For pairwise, agreement with and without ties, against chance rates of 33% and 50%.
- Where κ against the maintainer is below 0.8, the headline interval uses prediction-powered
  inference (Angelopoulos; Boyeau), combining the human labels with the judge labels.

Estimated maintainer time: about 2–3 hours of labelling, plus the approval passes.

---

## 9. Baseline and runs

- **Baseline.** Production's configuration is run **twice** on each corpus version, then
  **frozen**. Each run keeps:
  - its outputs at every stage;
  - **snapshots** of the bank after retain and after consolidation, which are the inputs for
    isolated runs.
- **Noise floor.** The two baseline runs, scored against each other as if they were two
  configurations. It is shown next to every difference.
- **Drift check (optional).** A fresh production run, to confirm the archive still represents
  production.
- **Isolated run (main result).** Each stage a configuration changes runs on the baseline's
  snapshot of that stage's input:

  | Stage changed | Input |
  |---|---|
  | Retain | the documents |
  | Consolidation | the facts snapshot |
  | Refresh | the facts and observations snapshot |
  | Reflect | the full baseline bank |

  Challengers run twice, like the baseline, to halve run-to-run variance.
- **End-to-end run (secondary).** One full replay under the configuration. Every outdated claim,
  dropped nugget and wrong answer is traced to the stage it came from (HaluMem: extraction errors
  carry forward).
- **A configuration that changes every stage** gets every isolated run plus the end-to-end run.

The reasons for this structure are in ADR 0001.

---

## 10. Statistics

Set before any run: the primary measures and margins (§1), α = 0.05, and Holm correction across
the comparisons in one evaluation.

| Quantity | Method |
|---|---|
| Per-document and per-question differences | paired permutation test; bootstrap clustered by bank, with the cluster count reported; Bayesian paired interval as a cross-check |
| Proportions | Wilson or Beta(1, 1) intervals (Bowyer) |
| Non-inferiority / equivalence | one-sided test against the margin; TOST for "equivalent"; otherwise "not distinguishable at this n" |
| Pairwise | sign test on decisive pairs under the both-order rule; Wilson interval; ties counted as half, bootstrapped |
| Length-controlled pairwise | logistic mixed model, document as a random effect |
| Gold Q&A | exact McNemar |
| Human-corrected estimates | PPI |
| Power | computed before each evaluation from the noise floor; the report states the smallest detectable effect |

**Sizing**, from our own 1.3.1 data. The SD of per-document coverage differences was:
- 0.07–0.12 between same-model reruns;
- 0.18–0.28 between models.

Detecting a 5-point difference at 80% power therefore needs about 100–250 paired documents when
each configuration is run once. Isolated runs and 2 runs per configuration shrink the noise. With
~100 documents, most comparisons should reach 80%. For the noisiest, the report gives the smallest
detectable effect instead of claiming more.

---

## 11. Running it

- **Code.** The repository is a uv project with pinned numpy, scipy and statsmodels. The
  statistics are unit-tested against known values. Judge clients are plain HTTP for Gemini and
  subprocess for `claude -p`, and every call is cached and resumable.
- **Infrastructure.** Runs use the `hindsight-bench` container with its own Codex login, never
  production's.
- **Budget.** Before starting, the framework prints a cost estimate (Gemini dollars, Claude call
  count) and **asks the maintainer to set the cap**. If spend reaches the cap, it pauses and
  **asks before stopping**.
- **Outputs.** Stored outside the repo, because they contain bank content:

  ```
  $MEMDRIFT_HOME/score/
    corpus-v1/            documents, change histories, probes, questions, reference/, audit/
    baseline-v1/run{1,2}/ outputs per stage, snapshots/
    evals/<name>/         config, declared gain, runs, labels/, human/, report.md, report.json
  ```

- **Report.** `report.md` opens with the reliability table (§7). Then come:
  - the recommendation and the rule's verdict on each primary measure;
  - the secondary measures;
  - probes;
  - pairwise;
  - the end-to-end trace.

---

## 12. Build order

| Phase | Work | Maintainer time |
|---|---|---|
| 0 | Library: judge clients, cache, evidence check, statistics with tests, labelling page | — |
| 1 | Corpus v1: document selection, change-history mining, probes, reference, questions | approvals + nugget audit, ~3–4 h |
| 2 | Baseline v1: 2 replays of production, with snapshots | — |
| 3 | Pilot on 6 documents and 6 queries, then rubric freeze | read the disagreements |
| 4 | Human labelling | ~2–3 h |
| 5 | First evaluation: re-test the 1.3.1 question (gpt-6.1-sol vs gpt-6.2-sol and one fast model) on corpus v1 | — |

Each phase that calls Gemini or Claude starts with an estimate and the cap question.

### Phase 1 done (2026-12-07): corpus v1

Outputs are under `$MEMDRIFT_HOME/score/corpus-v1/`, outside the repository.

| Part | Result |
|---|---|
| Documents | 156 across 5 banks (project-b 69, project-a 47, project-c 17, dotfiles 13, website 10); 127 conversations, 23 chats, 3 git logs, 2 surveys, 1 note |
| Change histories | 68 (3 confirmed by the maintainer, 65 on Claude's second opinion); 45 fully linked in the reference, 33 link gaps in `reference-gaps.json` |
| Reference | 6,160 nuggets, 239 of them superseded by a later state |
| Questions | 237 of 252 drafts kept by Claude: 152 gold, 85 queries; 72 multi-doc, 60 identifier, 50 unanswerable, 30 current-state, 25 single-doc |
| Probes | 30, balanced on explicit/implicit, 1/3 changes and near/far (22 confirmed, 8 edited by Claude) |
| Gemini spend | $119.80: reference $90.69, neon pilot $9.77, questions $7.30, propose $6.11, writer tests $3.39, probes $2.55 |
| Claude calls | about 1,030 on the subscription (writers, reviews, audit) |
| Maintainer time | about 30 minutes: 3 change histories and a 30-item spot check |

**Quality, from the 30-item spot check** (15 questions, 15 nuggets, one rater; a sanity check, not a
validation, §8):

| Set | Claude's rate | Agreement with the maintainer | PPI-corrected rate |
|---|---|---|---|
| Questions kept | 94% | 93% | 87% [74%, 101%] |
| Nuggets correct (150 sampled) | 77% | 80% | 84% [60%, 108%] |

The nugget recall check found 27 missing items over 8 short documents. κ is not reported for
either set, because almost every spot-checked item was rated good, which makes κ meaningless.

**What changed from the plan above:**
1. **Approvals and the nugget audit went to Claude.** The planned 3–4 hours of approvals and audit
   became Claude's second opinion plus a 30-item spot check. Wider human review is an option, not the
   default.
2. **The reference writer is gemini-4-hydrogen, not neon.** A neon pilot put the full reference at
   about $190. Hydrogen with high thinking covered 40 of 41 vital nuggets for about 40% of the cost.
3. **Long documents are written in 60k-character windows** (1,500 overlap). The required documents
   run to 823k characters.
4. **The audit judge reads the whole document** (up to 400k characters; a longer one is cut around
   the matching line). Judged against a 1,500-character excerpt, Claude said "can't tell" on 46 of
   150 nuggets and agreed with the maintainer on 67%.
5. **Budget caps are approximate.** Calls already in flight can cross the cap by about the price of
   one call. propose ended at $6.11 on a $6 cap, probes at $2.55 on $3.

**Known limits:**
- The intervals are wide (±24 points for nuggets), because only 15 items per set were hand-checked.
- 33 changes in the histories have no supersede link in the reference, so a nugget can stay
  current after it changed. Current-state questions on those changes may accept an outdated answer.
- The questions come from the same nuggets they are scored against, so a fault in the reference
  carries into the gold answers.

### Phase 2 done (2026-12-09): baseline v1

Production's configuration (gpt-6.1-sol on every role, reasoning low, hs-rerank-1) replayed corpus v1
twice on the bench (`replay.sh`), 0 errors in either run. Outputs and snapshots are under
`$MEMDRIFT_HOME/score/baseline-v1/run{1,2}/`; each run's database is kept in its
own volume, `hindsight-v1-run{1,2}-db`.

| | run1 | run2 |
|---|---|---|
| Wall clock (2 lanes) | 11.3 h | 11.5 h |
| Facts after retain | 5,634 | 5,644 |
| Answers (237 questions + 30 probes) | 267, 0 errors | 267, 0 errors |
| Pages that only say memory has no record | 9 of 62 | 8 of 62 |
| Codex calls / tokens in / out | 4,857 / 70.0M / 3.2M | 4,843 / 69.3M / 3.2M |
| Snapshots | 15 (retained + consolidated per bank, consolidated per probe bank) | 15 |

Per bank, consolidation took far longer than retain: project-a 3.7 h (retain 1.6 h), project-b
3.1 h (retain 1.5 h). Fact counts per bank differed between the runs by 0.3–5% (website 336 vs 319).

**What changed from the plan above:**
1. **Banks run in 2 parallel lanes** (project-b | the other 4), which halves the wall clock without a
   second container. Lanes share the bench, so per-call latency is not comparable across stages.
2. **Pages are created with every refresh trigger off** (after consolidation, cron, full cron) and
   refreshed once, so each page is a single, timed snapshot rather than whatever a cron left behind.
3. **The live page definitions are frozen** in `corpus-v1/live.json` (62 pages created before
   2026-12-06). Each page is read one by one, because the page listing returns `source_query` as null.
4. **A pilot (project-c alone) ran first**, in `baseline-v1/pilot/`. It is not part of the
   baseline.

**Known limits:**
- About 9 of the 62 pages ask about work that corpus v1 does not contain (mostly ticket pages such
  as ABC-533 and ABC-416), and the baseline correctly says it has no record. Phase 3 must leave them
  out of page scoring, or count an abstention as correct.
- Each run is one sample per stage. The noise floor (§9) is only as good as two runs allow.

### Phase 3 done (2026-12-09): rubric pilot and freeze

The frozen rubric is `stage-labels-v2:68431ba7780a` (`labels.py`; a test fails if a prompt or schema
changes). The sample was 6 documents (one per bank, plus a second project-b document), 6 questions
(4 gold, 2 query) and 3 pages, all from both baseline runs, so 103 units per judge. The labels and
agreement tables are in `$MEMDRIFT_HOME/score/pilot-v1/` (v1) and
`pilot-v1/stage-labels-v2/`.

| Label | v1 agreement (κ) | v2 agreement (κ) |
|---|---|---|
| facts.support | 83% (0.39) | 96% (PABAK 0.92) |
| facts.missed_change | 89% (0.71) | 97% (0.89) |
| facts.standalone | 95% (0.28) | 96% (PABAK 0.92) |
| facts.in_mission | 95% (0.56) | 99% (0.75) |
| facts.matches (exact nugget set) | 71% (0.70) | 71% (0.70) |
| observations.attribution (worst claim) | — | 92% (0.49) |
| observations.outdated | 96% (0.44) | 99% (0.57) |
| recall.present | 82% (0.69) | 90% (0.82) |
| answer.grade | 12/12 | 11/12 (0.83) |
| answer nugget presence | — | 76% (0.65) |
| page parts | — | 67% (0.17), n = 18 |
| claim precision, answers / pages | — | mean difference 0.05 / 0.04 |

Spend: Gemini $30.68 on a $60 cap (two passes); Claude 206 calls on the subscription.

**What the revision fixed.** Most of v1's disagreement came from code, not wording:
1. **Markdown in quotes.** The evidence check failed on Markdown marks: 28 of Gemini's 29 downgraded
   facts quoted the document correctly. `normalise` now ignores `*` and backticks.
2. **Echoed text.** Judges often returned an item's text instead of its id, so those labels were
   lost. Items now resolve by id or by unique text.
3. **Where changes come from.** "Known changes" were built from the reference's supersede links,
   which point plan → implementation and sometimes backwards. They now come from the 68 confirmed
   histories.
4. **Partly attributed claims.** A "partly" claim with an empty quote was forced to unsupported. It
   now stays partly.

The prompts gained time-scoped support, a narrower missed_change ("still pending" facts that this
same document later resolves), a stricter standalone, fields judged independently, attribution and
outdated rules, nugget "full" without dates or hashes, and pages fixed to three parts (what, why,
current state).

**What changed from the plan above:**
1. **in_mission is redefined** as project technical content vs chatter or remarks about the document.
   Conversations are retained under the banks' git-commit mission, so "does the mission ask for this?"
   was ill-posed. That mismatch also yields retain meta-facts ("no commit diff in this chunk"), which
   is a finding about the production configuration.
2. **Agreement for skewed labels uses PABAK**, not raw κ. support and standalone are ~96% one value,
   which makes κ meaningless there.
3. **The maintainer approved a rubric diff instead of reading each disagreement.** Claude grouped the
   disagreements by cause.

**Escalation (§7) from the start:** both judges label every item, with a third call on
disagreements, for fact→nugget matches, in_mission, observation attribution and outdated, answer
nugget presence, and page parts (`labels.DOUBLE_JUDGED`).

**Known limits:**
- Gold questions' outdated lists still come from the reference's supersede links (phase 1 limit),
  so answer.outdated can miss or misflag. It was 12/12 in the pilot.
- Page claims are checked against the bank's whole reference, so page scoring is limited to banks
  whose reference fits in one prompt (dotfiles, project-c, website). project-b and
  project-a pages need retrieval first.
- Fact→nugget matching compares exact nugget sets. Per-pair agreement would be higher, and the
  double judging covers it meanwhile.

### Phase 4 done (2026-12-09): spot check of the frozen rubric

Phase 4 replaced the planned 2–3 hours of labelling with a 30-item blind spot check over the pilot's
labels (`build spot-labels`), weighted to the weak labels:
- 7 observation attribution
- 5 fact support
- 4 fact→nugget matches
- 3 each: missed_change, in_mission, observation outdated, recall
- 2 answer-nugget presence

Labels are in `pilot-v1/stage-labels-v2/spot/`. It is one rater, so this is a sanity check, not a
validation (§8).

| | Agreement |
|---|---|
| Gemini vs Claude | 30/30 |
| Maintainer vs judges | 18/30 (60%); every disagreement is against both judges together |
| facts.support, facts.in_mission | 8/8 |
| observations.attribution / outdated, recall | 9/13 |
| facts.matches, missed_change, answer-nugget presence | 1/9 |

**Disagreements by cause:**
1. **full vs partial (5).** The maintainer marks a nugget "full" when the main point is covered. The
   rubric needs every distinct claim. Recall-type measures are therefore strict, and a "full" rate
   is a lower bound on what a reader would accept.
2. **missed_change on proposals (3).** A fact that says "pending confirmation" or "a proposal, not a
   confirmed decision", which the same document later confirms: the judges call it stale, the
   maintainer calls it history. This is genuinely ambiguous; read missed_change as an upper bound.
3. **Probable slips (2)**, and **attribution/outdated (2)** where the judges' reading holds.

The disagreements were not relabelled: re-asking only disagreements would bias agreement upward.
PPI correction per label is not meaningful at 2–7 items per label, so phase 5 reports judge-only
rates with this table beside them.

### Phase 5 (reduced) done (2026-12-09): noise floor of the baseline

The plan above (2 challengers, Gemini labels on every item) was estimated at about $800 of Gemini,
so phase 5 was cut back to the noise floor only. Claude Opus labelled every unit of both baseline
runs with the frozen rubric, on the subscription, with no Gemini spend:
- 2,267 units: facts in 60-fact batches; observations in 25-observation batches, de-duplicated per
  bank; 474 answers; 60 pages.
- 2,225 Claude calls over about 8 hours.
- Paused once on the subscription's usage limit and resumed.

Output is `score-v1/stage-labels-v2/noise.{json,md}`; the build steps are `score` and `noise`.

| Measure | n | run1 | run2 | Detectable effect (80%, α 0.05) |
|---|---|---|---|---|
| facts.vital_recall | 156 docs | 0.707 | 0.713 | 0.026 |
| facts.precision | 156 | 0.972 | 0.973 | 0.014 |
| facts.missed_change | 156 | 0.123 | 0.124 | 0.014 |
| observations.attribution_precision | 156 | 0.943 | 0.932 | 0.017 |
| observations.outdated_claims | 156 | 0.007 | 0.008 | 0.005 |
| recall.nugget_recall (observations) | 156 | 0.751 | 0.746 | 0.036 |
| answer.strict accuracy | 237 questions | 0.890 | 0.869 | 0.057 |
| answer.nugget_recall | 187 | 0.717 | 0.714 | 0.051 |
| answer.grounded_precision | 221 | 0.846 | 0.846 | 0.034 |
| page.claim_precision | 30 pages | 0.816 | 0.837 | 0.031 |

No run-to-run difference survives correction across the 23 measures; the smallest raw p is 0.03,
on in_mission, a 0.4-point difference.

**Reading:**
- Facts, observations and pages are stable between runs, so a 2–4 point change there is
  detectable.
- Answers are the noisiest: strict accuracy moved 2 points between identical configurations, and a
  challenger needs about a 6-point difference to be detected.
- *Corrected 2026-12-10:* accuracy first counted only answers graded "correct", so a correct decline
  on an unanswerable question (graded not_attempted, as the rubric allows) scored 0. Accuracy was
  0.747 vs 0.717 (detectable 0.064) before the fix. not_attempted is now the false-abstention rate on
  the 187 answerable questions (0.021 in both runs, detectable 0.030).
- strict equals relaxed accuracy: no answer was graded correct-but-outdated.
- The detectable effects assume a challenger's paired differences are as noisy as two baseline
  runs. A different model adds its own variance (§10: SD 0.18–0.28 between models), so read these
  as lower bounds.

**Changes from the plan:**
- Claude only. Gemini–Claude double judging was not run for the weak labels, so these labels carry
  no cross-judge check beyond the pilot.
- No challengers were run. The 1.3.1 question (gpt-6.1-sol vs gpt-6.2-sol) stays as the earlier
  eval left it.

### Challengers: one command per configuration (2026-12-09)

The benchmark is fixed: corpus v1, both baseline runs, rubric stage-labels-v2 and Claude scoring. A
challenger is only a config file, `challengers/NAME.conf`, giving MODE (`reflect` or `all`), MODEL,
PROVIDER, an optional BASE_URL, and API_KEY_VAR, the name of the env var that holds the key.

`./challenge.sh NAME` does the following:
1. Starts the bench on the challenger's own database volume.
   - reflect mode uses a copy of baseline run2's volume.
   - all mode uses a fresh volume per run.
   - Baseline volumes are only read.
2. Runs the stages.
   - reflect mode: `reflect-only` answers the 237 scored questions on run2's finished banks and
     pages.
   - all mode: a full `replay`.
3. Stops if any answer failed. A rerun asks again only the failed ones.
4. Claude-scores the outputs with the same units as the baseline (`score --challenger`), at $0
   Gemini.
5. Writes `compare.md`: paired per unit against the baseline run it was built on, Holm-corrected,
   with the noise floor's detectable effect beside each measure.

Each step resumes when rerun. Outputs go to `score/challengers/NAME/`.

---

## Revision (2026-12-10): Recall stage, trace capture, Traps, and low-cost evaluation

Informed by reviewing `hindsight-system-evals` and by `corpus-v1` spend (70M replay tokens per run,
$119.80 Gemini reference build, 2,225 Claude scoring calls), the framework adds four mechanisms
while keeping `corpus-v1` and `stage-labels-v2` frozen. Everything below is planned work to be
implemented in Step 2 (non-breaking `corpus-v1` code) and Step 3 (`corpus-v2`).

### Relationship to `hindsight-system-evals`

**Strict separation + selective borrowing.** `hindsight-system-evals` is Hindsight's engine
capability and regression suite (synthetic/frozen cases, pass rates + `trap_count == 0`). `memdrift`
stays an operator's configuration-decision framework on real project banks (archived baselines,
noise floor, paired permutation tests, Holm correction). `memdrift` does not wrap or invoke
`hindsight-system-evals`; it borrows specific mechanisms that strengthen real-bank evaluation.

### 1. Recall as a fifth Stage (`ADR 0002`)

`recall` is promoted to a first-class **Stage** (`retain`, `recall`, `consolidation`, `refresh`,
`reflect`) so embedder and reranker configurations can be evaluated without LLM reasoning noise or
token cost.

- **Isolation:** Baseline banks will be exported via `export_bank` (which strips `embedding` and
  `search_vector` in Hindsight `v1.3.1`) and re-imported via `import_bank` under
  `HINDSIGHT_API_LLM_PROVIDER=none`, re-embedding the frozen facts and observations with the
  challenger's embedder/reranker.
- **Scored set:** `corpus-v1` holds 237 questions (152 gold questions + 85 queries). The 50
  unanswerable questions have empty `supporting_documents` (`src/memdrift/questions.py`) and are
  excluded from IR scoring, leaving **187 scorable answerable questions**.
- **Document mapping & scoring (deterministic, zero LLM judge):**
  - **Primary IR metrics** score **facts only** (`types=["world", "experience"]`), where every
    returned unit maps 1:1 to a single `document_id`, collapsed to best rank (`pytrec_eval`-aligned
    definitions): `nDCG@10` within **3 points** and `Recall@10` within **5 points**.
  - **Secondary measures:** `MRR`, `MAP@10`, `Hit@10`, `R-precision`, `mean_documents_returned`
    (guards against token-budget starvation), plus an observation-inclusive diagnostic run that
    expands each returned observation to all of its source facts' `document_id`s at the
    observation's rank.
- **Terminology & on-disk naming:** `GLOSSARY.md` distinguishes **Recall** (this Hindsight
  retrieval stage), **Nugget recall** (the evaluation measure), and IR **`Recall@k`**. Because
  `src/memdrift/build.py` currently uses `"recall"` as the stage key and directory
  (`run/recall/*.json`) for consolidation nugget-recall labels (`labels.py` defines `label_recall`),
  Step 2 will rename that key to `nugget_recall` (migrating existing `baseline-v1` directories in
  `$MEMDRIFT_HOME/score/` after maintainer approval) so `run/recall/` belongs cleanly to the Recall
  stage.

### 2. Public LLM trace capture & cost accounting

- `bench/base.env.example` already sets `HINDSIGHT_API_LLM_TRACE_MAX_CHARS=2000000` (sufficient for
  `corpus-v1`'s ~823k-character transcripts plus prompt overhead); `bench/up.sh` must not override
  it with a lower cap.
- Step 2 will add `/llm-requests` fetching to `replay.py` and `challenge.sh` (nothing calls it yet)
  and archive traces strictly under `$MEMDRIFT_HOME/score/` (never in the repo):
  - **All stages:** per-call summary metrics (`operation`, `scope`, `status`, `input_tokens`,
    `cached_tokens`, `output_tokens`, latency).
  - **`reflect`, `refresh`, and any failed/empty `retain` or `consolidation` calls:** full prompt
    and tool-call payloads, enabling **retrieval-vs-reasoning attribution** on failed answers and
    pages.
- `compare.md` will compute exact **USD per stage** from traced tokens + provider price tables
  (including cached-token discounts) and report **Δ USD** and **quality-per-dollar** alongside
  quality deltas, so cost efficiency can be verified cleanly whenever declared as the pre-run gain
  (§1).

### 3. Low-cost evaluation architecture (`ADR 0003`)

Targets all three pay-as-you-go token sinks without weakening statistical rigor. Every paid step
still requires showing a cost estimate and obtaining a maintainer-approved spending cap before
running (§11).

1. **Tiered `Screen` → full-corpus runs with statistical early stopping.** Each corpus version
   defines a fixed, versioned, stratified **Screen** (`screen-v1`, ~25–40 docs / ~60 questions).
   Challengers run on the Screen first and stop early **only** when a Holm-corrected one-sided
   paired test across the screened primary measures (`p < 0.05`) shows the configuration is worse
   than a primary margin, when it fails a deterministic Recall gate, or when it trips the
   failed-answer gate (`> 0` failed or empty answers after retry unless `ALLOW_FAILED=1`, matching
   `challenge.sh`). A Screen can only reject, never recommend.
2. **Isolated-stage defaults.** `recall` runs with `HINDSIGHT_API_LLM_PROVIDER=none`; `reflect`
   runs on a copy of baseline `run2`'s volume with `WORKER=false`; full-corpus replays (`MODE=all`)
   run only when `retain` or `consolidation` changes and after passing the Screen.
3. **Versioned 3-tier scoring cascade (`stage-labels-v3`, PPI-calibrated):**
   - `stage-labels-v2` remains frozen (Claude-only) for existing `corpus-v1` comparisons. Moving
     labels onto a new judge changes the rubric (§7), so the cascade will ship as **`stage-labels-v3`**
     with its own pilot and agreement check against `stage-labels-v2` before adoption:
   - **Tier 1 (Code, $0):** `recall` IR metrics, identifier matching, evidence-quote validation,
     counts, lengths.
   - **Tier 2 (TypeSafe Jev System One, ~$0.042/1M input tokens observed 2026-12-10):** small-state,
     quote-free binary/enum labels (`facts.standalone`, `facts.in_mission`, `observations.outdated`,
     `answer.outdated`, `answer.grade`, and `corpus-v2` `trap`). *(Updated 2026-12-12: `facts.support`
     stays on Tier 3 `ClaudeJudge` so verbatim evidence-quote verification over long documents is
     preserved, matching Issue #2.)*
   - **Tier 3 (`ClaudeJudge` subscription escalation):** low-confidence Tier 2 items and complex
     labels (nugget matching, claim splitting).
   - Cascade rates are calibrated with `stats.ppi_mean` against the human/Claude gold sample.
4. **`corpus-v2` reference build (<$10 or $0 API):** cap/excerpt long transcripts (~30k–60k chars
   around change-history spans, preserving `n` at 5–10× fewer tokens) and use subscription-first
   reference writers (Claude + Codex, or 1 cheap flash model + Claude).

### 4. Traps and targeted probes (specced for `corpus-v2`)

`corpus-v1` and `stage-labels-v2` remain frozen; these additions take effect when `corpus-v2` is
opened:

- **Trap (`GLOSSARY.md`), versioned as `trap-labels-v1`:** a pre-authored specific falsehood on a
  **probe** or **gold question**, scored separately from stage labels (via Tier 2 Jev with Tier 3
  escalation) so stored or asserted falsehoods are never averaged into coverage.
  - **Recommendation rule:** Gold-question `trap_rate` is a **primary gate** with margin tied to
    the measured noise floor: `max(3 points, baseline detectable effect)` (avoiding false failures
    from single-answer variance). Probe `trap_rate` stays **diagnostic only** (never pooled,
    preserving ADR 0001).
- **Targeted diagnostic probes** covering concrete Hindsight failure modes: event date vs.
  `mentioned_at` recency, cross-section knowledge-page consistency, borrowed-dimension no-invention
  (dates/owners/places from neighbouring subjects), and speaker attribution.

### Rollout order

1. **Step 1 (docs & domain model):** `GLOSSARY.md`, `ADR 0002`, `ADR 0003`, and this `DESIGN.md`
   revision.
2. **Step 2 (non-breaking `corpus-v1` code):** `/llm-requests` trace capture + USD/attribution in
   `compare.md`, renaming `build.py`'s `recall` key → `nugget_recall`, zero-LLM `recall` stage
   runner + deterministic IR metrics, `screen-v1` tier support, and the `stage-labels-v3` 3-tier
   scoring cascade + pilot (plus updating `README.md`, `docs/index.html`, and `llms.txt`).
3. **Step 3 (`corpus-v2`):** length-bounded documents, subscription-first writers, `trap-labels-v1`
   pre-authored Traps, and targeted failure-mode probes.

---

## References

Sources of the first fact scorer:
- Min et al. 2023, *FActScore*, EMNLP.
- Voorhees 2003, *Overview of the TREC 2003 QA Track* (nugget evaluation, vital/okay).
- Nenkova & Passonneau 2004, *The Pyramid Method*, HLT-NAACL.
- Wei et al. 2024, *SAFE / F1@K*, NeurIPS.
- Choi et al. 2021, *Decontextualization*, TACL.
- Zheng et al. 2023, *Judging LLM-as-a-Judge*, NeurIPS.

All other short names (AutoNuggetizer, HaluMem, FreshQA, Memora, LongMemEval, MemoryAgentBench,
SimpleQA, MuSiQue, SQuAD 2.0, Dubois, Hu, Wang, Shi, Bavaresco, Calderon, Shankar, Angelopoulos,
Boyeau, Miller, Bowyer, Card, AMA-Bench, AlpsBench and others) have full citations in
`bench/v131/RESEARCH.md`. Voorhees 2003, Nenkova & Passonneau 2004 and Choi et al. 2021 are cited
from memory; their primary sources were not re-opened.

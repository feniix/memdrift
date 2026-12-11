# memdrift

A self-hosted Hindsight memory server for coding agents, and the benches that decide how it is
configured. Hindsight's own terms are used as Hindsight defines them; the evaluation terms are
ours.

## Hindsight memory

**Fact**:
One unit of memory that retain extracts from a document, typed world or experience. It carries
when Hindsight learned it and, optionally, when it happened.
_Avoid_: memory unit (outside API contexts), extraction

**Observation**:
A consolidated belief built from several facts, which records how a state changed rather than
overwriting it.
_Avoid_: summary, insight

**Mental model**:
A standing answer to one question about a bank, rewritten in the background as the bank learns.
_Avoid_: page (on its own)

**Knowledge page**:
A mental model with wiki defaults: built from observations and organised in folders.
_Avoid_: page (on its own), doc

**Consolidation**:
The step that turns new facts into created, updated or deleted observations.
_Avoid_: merge, dedup

**Recall**:
Hindsight's retrieval step: returning ranked facts and observations for a query using semantic,
keyword, graph and temporal search plus reranking. Distinct from nugget recall (an evaluation
measure) and IR Recall@k (a document-level retrieval metric).
_Avoid_: search, retrieval (when naming the Hindsight stage), nugget recall

**Refresh**:
The rewrite of a mental model or knowledge page after its scope has learned something new.
_Avoid_: regeneration, rebuild

**Stale**:
Hindsight's freshness state: an observation or mental model that newer facts have not yet reached.
Never an evaluation error label.
_Avoid_: outdated (for this sense)

## Evaluation

**Configuration**:
Everything that can change memory quality and is compared as one unit: a model per role, an
embedder, a reranker, a Hindsight version, a retain mission, an extraction mode, a reasoning
effort.
_Avoid_: candidate, model (when more than the model differs)

**Corpus**:
A versioned set of source documents, questions and change histories that configurations are
scored on. Results are only compared within one corpus version.
_Avoid_: dataset, eval set

**Baseline**:
The production configuration's archived outputs on a corpus version: two runs, made once and
reused by every later evaluation on that version.
_Avoid_: incumbent, control, reference (that is the nugget set)

**Stage**:
One step of the memory pipeline that a configuration can change: retain, recall, consolidation,
refresh or reflect.
_Avoid_: phase, role (except for the model-per-role setting)

**Screen**:
A fixed, stratified subset of a corpus version used to reject clearly worse configurations cheaply
before a full-corpus evaluation. A screen can reject a configuration, never recommend one on its
own.
_Avoid_: smoke test, mini corpus, quick eval

**Isolated run**:
A run of one stage on the baseline's archived inputs to that stage, so any difference belongs to
that stage alone. The main result for each stage a configuration changes.
_Avoid_: unit test, ablation

**End-to-end run**:
A full replay of the corpus through every stage under one configuration, used to trace which
stage an error carried forward from.
_Avoid_: full run, integration run

**Noise floor**:
The difference between the baseline's two runs, scored as if they were two configurations; the
smallest difference that means anything.
_Avoid_: variance, jitter

**Change history**:
A real subject in the corpus whose state changes across documents (a ticket, a setting, a model
choice), with each state and the document that set it. The main measure of handling change.
_Avoid_: change set, update pair

**Probe**:
A synthetic change history, written to vary one factor (how explicit the change is, how many
changes, how far apart). Diagnostic only; never pooled with change histories.
_Avoid_: synthetic change, injected doc

**Reference**:
The frozen, versioned set of nuggets for a corpus, with links from each superseded nugget to the
one that replaced it. Written before any configuration's output is seen.
_Avoid_: answer key, gold list

**Nugget**:
One unit of information the reference says a good output should contain, rated vital or okay.
_Avoid_: key item, SCU, proposition

**Nugget recall**:
The share of reference nuggets covered by an output (facts, observations, knowledge pages or
answers), weighted by importance. An evaluation measure, distinct from Hindsight's recall stage
and from IR Recall@k.
_Avoid_: recall (on its own)

**Gold question**:
A benchmark question drafted from the reference with answer nuggets, supporting documents (empty
when unanswerable) and an outdated list, covering multi-doc, identifier, current-state and
unanswerable mixes. Distinct from reflect/page queries and synthetic probes.
_Avoid_: test question, eval prompt

**Query**:
A reflect or knowledge-page prompt drafted from the reference (or reused from production page
definitions) to test synthesis and page refresh alongside gold questions.
_Avoid_: prompt, question (when distinguishing from gold questions)

**Claim**:
One atomic assertion taken from an observation, knowledge page, mental model or reflect answer
for scoring.
_Avoid_: fact (reserved for retain output), statement

**Outdated claim**:
A claim that presents a superseded state as current when the system had already received the
newer fact. Only observations, mental models, knowledge pages and answers can make one; recording
the change ("previously X, now Y") is not one.
_Avoid_: stale (Hindsight's freshness term), obsolete

**Untimed state**:
A fact that states a changeable condition (open, not implemented, a setting's value) as timeless,
without when it happened. When Hindsight learned it does not count as timing.
_Avoid_: undated fact, unanchored claim

**Missed change**:
A fact that reports an earlier state as the outcome when the same document later records a
different one.
_Avoid_: in-document staleness

**Trap**:
A pre-authored specific falsehood on a probe or gold question that a configuration must not
assert. Scored separately from coverage so a stored or asserted falsehood is never averaged away.
_Avoid_: negative criterion, bait

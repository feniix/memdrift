# Archived baseline, isolated stage runs, and real change histories as the main measure

The memory scoring framework (`DESIGN.md`) makes three linked choices, settled on
2026-12-06.

1. **The baseline is archived, not re-run.** Production's configuration is run twice on each
   corpus version, and its outputs and bank snapshots (after retain, after consolidation) are
   frozen.
2. **Each changed stage is judged by an isolated run** on those snapshots. One end-to-end replay is
   only a secondary trace of where errors carried forward.
3. **Real change histories found in our own banks are the main test of handling change.**
   Synthetic probes are diagnostic and never pooled with them.

**Why.**
- Retain is not deterministic. Same-model reruns differed by an SD of 0.07–0.12 per document on
  nugget recall in the 1.3.1 eval. So an end-to-end comparison mixes the stage under test with
  upstream noise, needs far more documents, and cannot say which stage caused a difference.
- Archiving makes every later evaluation cheaper and comparable on the same inputs. The two
  archived runs give a standing noise floor.
- The literature finds synthetic memory data too explicit and homogeneous (AlpsBench, REALTALK,
  CloneMem), and an optimistic stand-in for real use (Memora). The closest agent-memory benchmark
  (AMA-Bench) keeps real trajectories as its main set and synthetic ones for scale. Our banks are
  our own, so real data's usual costs, privacy and annotation, mostly don't apply.

## Considered options

- **A fresh baseline run alongside every challenger.** It catches upstream or session drift, but
  doubles cost and gives no fixed inputs for isolation. It is kept as an optional drift check.
- **End-to-end as the main result.** It shows the real combined effect, but is noisier and blames
  no stage.
- **Synthetic-only change data.** It has known answers and full control, but systematically
  overstates performance on real reversals.

## Consequences

- Results are comparable only within one corpus version. A new corpus needs a new archived
  baseline, and the 1.3.1 numbers are not compared with corpus-v1 numbers.
- A Hindsight upgrade that changes the bank schema can make the snapshots unloadable. A baseline
  is tied to the Hindsight version it was made on, so a version-change configuration is compared
  end-to-end against a re-made baseline.
- Isolated runs miss interactions between stages. The end-to-end trace exists to catch those, and
  a configuration that changes every stage always gets both.

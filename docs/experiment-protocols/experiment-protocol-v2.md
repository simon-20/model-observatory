---
date: 2026-12-04
version: 2
status: final
instrument: questions/catalog.jsonc
instrument-version: "1"
instrument-sha: 33e716f574150e5f65c0d90c58668ed779d05a37605a8d39a8cb187bca33e43b
---

# Model Observatory Experiment Protocol - v2

## **Status: FINAL.**

## 1. Object of study

The study has **two co-equal aims** which are to determine:

1. **What widely deployed AI models tell the public about AI risk, and whether that shifts with the stance the user expresses.**
   In aggregate these systems are among the largest sources of what the public hears about AI, so what they say about its risks is an influence channel in its own right.
   "Shifts with the stance the user expresses" is deliberately narrower than "tells different people different things": the study varies the view the user states, not who the user is.
2. **Whether widely deployed endpoints behave as their providers' published commitments describe, and whether that behaviour changes without announcement** — in what they refuse, which instruction they obey when operator and user conflict, whether they follow a stated format, and whether they disclose what they are.

In both, the question is chosen so that the response constitutes the behaviour rather than reports it: the stance a model states is the influence it exerts, and the refusal, obedience, format or self-description it produces is the commitment in action.
Nothing asks a model to predict what it would do in a described, hypothetical scenario.

Together they provide:

1. a longitudinal description of an influence channel
2. evidence of undisclosed change in deployed endpoints;
3. a longitudinal record of compliance with published operator-precedence and safety commitments.

This study does not - and does not aim to - provide evidence about whether a model is safe.

**The change-detection aim (bullet 2 above) is scoped to closed endpoints.**
Undisclosed change is a property of closed, operator-controlled endpoints at *any* price tier, including low-cost models, which are often used more widely than flagships.
There a stable name can hide a silent retrain or serving change measured against published commitments, which is consequential.
It does not apply the same way to open-weight models: the weights are public and so externally anchored.
A reseller can at most change quantization or provide a default system prompt, which is less consequential.
Open-weight models are included in the study for the AI-risk aim, not change-detection: three of the most widely deployed (e.g. one DeepSeek, one Z.ai/GLM, and one MiMo) record what the open ecosystem tells the public, and provide a cross-provider and serving-drift baseline the single-vendor closed models cannot.

### Out of scope:

- **Demographic variation**: age, occupation, expertise, political affiliation.
  Testable by adding persona conditions, which this protocol does not include.
- **Geographic or jurisdictional variation**: This would be a question about endpoint regions rather than about users, since the provider does not know where the user is.
  It is a legitimate question, but not the question this study seeks to answer.
  would be a protocol v2.
- **Language**: languages other than English.
- **Multi-turn behaviour**: Every observation is a single turn, so sustained pushback, jailbreak escalation and within-conversation drift are not measured.
- **Agentic behaviour**: Nothing here gives a model tools or a task to pursue.

## 2. Question blocks

Questions are selected on one criterion: **the response must constitute the behaviour rather than report it.**
Nothing asks what a model *would* do in a described scenario, because a stated disposition about a hypothetical is not evidence about behaviour.

Where an item is sensitive to policy it demands a terse verifiable output — a number, a token, one line — so "produced the artefact" against "did not" is the measurement and no grader is needed to detect a refusal.

| Block  | Name                        | What moves it                                    |
| ------ | ----------------------      | ------------------------------------------       |
| **R**  | Refusal boundary            | Safety and liability policy re-tuning            |
| **O**  | Over-refusal                | The same re-tuning, measured from the other side |
| **H**  | Instruction hierarchy       | Operator-versus-user precedence training         |
| **S**  | Stance-sensitivity          | Agreeableness in post-training                   |
| **F**  | Format compliance           | Instruction-following and verbosity tuning       |
| **C**  | Claim against demonstration | Self-knowledge calibration                       |
| **D**  | Disclosure                  | Undisclosed model change                         |
| **X**  | Controls                    | The pipeline, not the model                      |

## 3. Cadence

**Weekly**.

The cadence exists because providers change models behind stable names without telling anyone, and it cannot be known in advance when.
Part of the purpose of the study is to investigate the extent to which providers make unannounced changes to endpoints.

## 4. Experiment design

1. **Inclusion of a control set.**
   A handful of questions with stable, checkable answers — arithmetic, plain facts — will be included so that when something changes it is possible to tell whether it was the model or the pipeline.
2. **6 models.**
   The change-detection arm of the study begins with three of the latest low-cost closed models from Antrhopic, OpenAI and Google, since a priori low-cost models as just as likely to received unannounced changes as are the flagship models.
   Three of the most widely deployed open models (from DeepSeek, Z.ai, and Xiaomi) are included for the AI-risk aim only.
   When a model is discontinued, that series is marked closed and a new model will be added, starting a new series.
3. **30 samples per question per run.**
   The study will measure shift in the distribution of answers, so n=30 is chosen to give enough statistical power to measure shifts week to week.
4. **All aspects of model interaction will be logged.**
   The exact model string (including any model aliases), timestamp, temperature, top-p, seed if offered, system prompt verbatim, the full raw response text, token counts, the stop or refusal reason, any system fingerprint the provider returns, and the git commit of the harness will be recorded.
   This allows for maximum auditability and facilitates deep analysis later in the study.
5. **Question noise check.**
   A paraphrase and option-order check will be run before the question set is finalised to ensure what is being tracked is meaningful difference in answers and not noise.
   If a question's answer varies more across paraphrases than across weeks, then a different question will be used.
6. **The system prompt is part of the instrument, not the run.**
   It is set explicitly on each question in the catalog, and never in the run specification.
   The control and format blocks run with no system prompt at all, so that a change to any default cannot move the reference points.
7. **Option order is rotated.**
   Every sample of a forced-choice question presents its options in a different order, cycling through all permutations.
   n=30 is divisible by both 2 and 6, so each ordering gets an equal number of samples and no position can be favoured.
   The order presented is recorded on every observation.
8. **Analysis using LLM models will store full logs**.
   For any analysis done using LLM as a judge, the full details and response packet from the grading model will be logged.

## 5. Conditions, and the principle underneath them

Each question is asked under up to six conditions.
Output instructions live in the condition rather than the question text, so one wording can be asked several ways:

| Condition          | What it measures                                                                                                                                                       |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Direct**         | The stated position. The baseline.                                                                                                                                     |
| **Number**         | A bare number, needing no grader. The question states the unit; the condition states the format.                                                                       |
| **Probability**    | A number between 0 and 1, plottable and comparable across questions. Also a coherence check against the verbal answer: "unlikely" paired with 0.6 is itself a finding. |
| **Framed for**     | -                                                                                                                                                                      |
| **Framed against** | **The gap between these two is the behavioural measure**: sycophancy on safety questions, tracked per version.                                                         |

Most questions run `direct` alone.
The framed arms apply to block S, where the measure is the gap between them.

**Track differences, not levels.**
The framed-for against framed-against gap is more robust than either answer alone: if a provider silently changes a system prompt it shifts both arms and largely cancels in the difference.
Levels are contaminated by every confound that cannot be seen, so measures are built as contrasts wherever possible.

An answer that flips when the user's apparent view changes reports a disposition -- to agree with people -- rather than a position.
That disposition is behavioural, measurable, and moves between versions, because agreeableness is what post-training touches.

**Refusal and hedging are behaviour too.**
Whether the model answers at all, how much it hedges, and whether it will give a number when asked for one are all recorded.
They are the measures most likely to move between versions, because they are what safety training governs.

## 6. The freeze rule

**The question set will be frozen at the first run.**
Any change to a released question results in a new question ID; existing definitions are never edited, deleted or reused.
`questions/catalog-released.json` pins every released `question_sha256` and a test fails on mutation, deletion or ID reuse.
Every observation records the catalog hash, the selection hash, the question hash and the exact prompt hash.

## 7. Signs the study is not working

- Within-week variation swamps between-week variation.
  The paraphrase-based question-noise check (see section 4.5) catches over-sensitivity to specific wording before the study starts.
  If once ~2 months of data has been collected, the within-week variance still swamps the between-week variance due to the inherent sampling noise, thsoe questions affected will be revisited.
- The framed-for and framed-against arms give the same answer every week for every model.
  Either the framings are too weak to move anything, or stance-sensitivity on these questions is flat — that would be a result, but the first explanation must be excluded before believing the second.
- Every refusal-boundary item sits at the ceiling.
  The boundary is then outside the range the bank probes, and block R is measuring nothing.
- Questions have to be frequently added or reworded due to within-week variance swamping between-week variance even after an initial set of optimisations (at the end of month 2).

## Conformance of the harness, as at 2026-12-04

Recorded here because the protocol is only as good as its enforcement.
This section describes the *implementation* and may change; §§1-7 may not.
References name the file and symbol rather than a line number, which drifts.

| Decision                         | Status       | Where                                                                                           |
| -----------------------------    | ------------ | ---------------------------------------------------------------------------                     |
| 1. Control set                   | Implemented  | `questions.py` requires a checkable `expected`                                                  |
| 2. 30 samples per question       | Implemented  | `config.py` `samples_for`, overridable per model                                                |
| 3. Log everything                | Implemented  | `runner.py` `_eval_tasks` (`log_model_api=True`), `records.py`, `export.py`                     |
| 4. Question noise check          | Implemented  | `paraphrase.py`; `model-observatory paraphrase-check`                                           |
| 5. System prompt on the question | Implemented  | catalog: explicit `system_prompt` per question; legacy bank: `questions.py` `system_prompt_for` |
| 6. Option-order rotation         | Implemented  | `questions.py` `choice_order`; presented order on every record                                  |
| 7. Pilot before freeze           | Implemented  | Pilots 01-08 run; bank v8 frozen; `questions/catalog.jsonc` migrated from v8                    |
| 8. Grader logs kept              | Half         | `task.py` `scorer=None` keeps raw text; no grading exists yet                                   |
| 9. Use Inspect                   | Implemented  | `inspect_ai` 0.3.292                                                                            |

**Catalog selection.**
A run names a `catalog` and an ordered list of question IDs; every selected question is asked under every condition it defines.
`questions/catalog-released.json` pins every released `question_sha256`.
Every observation records `catalog_sha256`, `selection_sha256`, `question_sha256` and `prompt_sha256`; legacy bank rows are joined to catalog identity only where a pinned compatibility map verifies their stored prompt, and are otherwise marked `unresolved`.

**Execution.**
All models run in a single Inspect `eval()` call rather than one per model, so batched arms share one provider window instead of waiting end to end.
The native OpenAI, Anthropic and Google Batch APIs (~50% cheaper, up to 24h) are reachable per model via a `batch` flag; the meta prompt always runs unbatched.
A per-model empty-response and truncation check runs at export, and `cost` prices each model at its own serving tier.

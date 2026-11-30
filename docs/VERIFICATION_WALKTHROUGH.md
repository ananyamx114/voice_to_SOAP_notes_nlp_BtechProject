# How the completed SOAP audit works

This describes the GPU-tested `fixed_note_spans_source_ids_v2` implementation,
not a proposed architecture. Read [measured results](../results/evidence-audit-2026-11-30/README.md)
alongside it. Source: `src/voice_to_soap/evidence_audit.py`; runner:
`scripts/qwen7b/audit_evidence.py`.

## 1. Inputs: existing note and matching transcript

The trained transcript-conditioned or rule-augmented Qwen adapter has already
produced four SOAP section strings. The audit receives that unchanged note and
the corresponding reference transcript. It does not read the gold SOAP note,
run ASR, consult an external medical knowledge base, or retrain a model.

The completed experiment selected five valid saved outputs per approach, in
filename order. This is a convenience subset; four encounters are shared.
Malformed generations were excluded from this audit subset, not repaired.
Their failures remain in the separate 200-example generation results.

## 2. Build source utterance records

The existing dialogue parser splits non-empty transcript lines and assigns
`U1`, `U2`, etc. It recognizes `[doctor]`, `[patient]`, `doctor:` and `patient:`
prefixes; otherwise the role is unknown. The original dialogue is separately
preserved. The parser strips line-edge whitespace and role prefixes, and the
resulting utterance content is the raw source for this audit.

`source_index` rejects empty/duplicate IDs or missing raw source text. When the
Python audit API receives existing utterance records it retains additional
fields, including timestamps, if supplied. **The completed saved-note experiment
assigned IDs from text after generation; it did not test original ASR IDs or
audio timestamp continuity.**

## 3. Partition the note deterministically

`fixed_note_spans` divides each section using newlines and sentence whitespace
before capital letters. It retains decimal points, punctuation and original
text. Each unit receives `C1`, `C2`, etc., its section, and start/end character
offsets into the original section string.

`validate_note_claims` checks that the spans account for all non-whitespace text
in section order. A model cannot rewrite a sentence or omit inconvenient text.
This is text accounting by construction, not factual accuracy or proof of atomic
clinical claims: spans can contain multiple assertions or abbreviation fragments.

## 4. Propose evidence IDs: first model call per span

The full, unadapted Qwen2.5-7B-Instruct receives one fixed note span and all
available source utterances with their roles and IDs. It selects at most six
relevant IDs. The instruction requests conflicting as well as agreeing evidence.
It returns IDs only, without rewriting the claim or generating quotations.

This is model-based source selection. It is not a trained retriever, vector
search, or a guarantee that the best evidence was selected. Important omitted
context is a possible failure mode.

## 5. Resolve and validate source links in Python

Python checks the selection's type, count and duplicate IDs. It looks up each
selected ID and copies that utterance's entire raw content as the evidence quote.
`audit_claim` then verifies that every ID exists and that every attached quote
matches the corresponding source text. It stores the source quote offsets.

Unknown IDs are errors; they are not silently dropped. Empty selections remain
missing evidence. These produce `invalid_evidence`, not an automatic supported
decision. In v2, quotes are copied by Python, so exact-match success is an
integrity property, not a measured ability of the model to quote accurately.
The original v1/control checker also accepts supplied partial source quotations.

## 6. Judge support: a separate model call

The same full base Qwen7B model receives the fixed span, its SOAP section and
only the selected full source utterances, including speaker roles. It returns:

| Verdict | Intended meaning |
|---|---|
| Supported | All assertions are explicitly stated or faithfully paraphrased |
| Unsupported | The selected evidence does not establish the assertion |
| Contradicted | The selected evidence explicitly conflicts with the assertion |
| Uncertain | The relation cannot be resolved confidently |
| Unresolved | Technical/model-response failure, not a semantic decision |

Its prompt explicitly covers questions, negation, uncertainty, historical status,
speaker attribution, dose, route, frequency, time and compound assertions.
These are **instructions to the model**, not independently validated rules for
each clinical phenomenon. A non-empty explanation is required. Invalid or failed
responses remain unresolved; a failure does not discard the other note spans.

The linker and judge use separate calls but the same model checkpoint, without
a verifier adapter. They are not statistically independent evaluators. The
model can select misleading evidence and then endorse its own selection.

## 7. Add a conservative numeric alert

Python extracts digit-based integer/decimal tokens from the claim and the cited
utterances. Claim tokens absent from the source inventory produce numeric review
flags, even if the semantic verdict is supported.

This does not bind a number to a drug or validate a dose, unit, sign, route,
frequency, physiological range or clinical appropriateness. Equivalent units,
number words or different numeral scripts can also create misleading alerts.
Signs are not represented in this simple token inventory. Do not confuse it with
the separate numeric-safe ASR evaluation protocol, which preserves punctuation.

## 8. Save the audit and retain clinician review

Per-span records contain unchanged note text, offsets, proposed source IDs,
source quotes, model verdict/reason, structural issues and numeric alerts.
Private model-call records preserve prompts, raw responses and token counts.
Run records pin the model revision, code/cohort hashes, generation parameters
and dependency versions. Completed cases are saved atomically; repeated model
requests can reuse cached responses after interruption under the same protocol.

A span clears automatic checks only when the verdict is supported and no numeric
alert exists. A note clears them only when all its spans do. This is **never
clinical approval**: `review_required` stays true and approval stays pending.
The audit neither rewrites the note nor silently deletes flagged statements.
The pending field is an enforced state in saved artifacts, not evidence of an
evaluated clinician interface or an actual clinician approval decision.

## A small example

Illustrative source:

```text
U1 [doctor] Do you have a fever?
U2 [patient] No fever, but I have a headache.
```

For a note span `Patient denies fever.`, the linker can select U2. Python copies
U2's text, and the judge assesses support. For `Patient has fever.`, the same
evidence should lead to contradiction. These are expected interpretations, not
additional measured experiment results.

The actual controlled experiment exposed a failure: a claim that the patient
reported chest pain was supported when its only source was the doctor's question
asking about chest pain. That record is published as a safe synthetic example.
Source links make this mistake inspectable; they do not prevent it by themselves.

## What the completed run establishes

Twenty-four author-defined controls produced 20 exact expected verdicts and one
false support. On ten selected saved notes, all 308 spans were processed: 277
model-supported, 23 uncertain, four unsupported and four contradicted. Eighteen
supported spans had numeric alerts, giving 49 spans with at least one automatic
review flag. No note cleared all checks; all require clinician approval.

These are executable audit outputs, not clinician-labeled factual precision,
omission recall, hallucination reduction, or end-to-end audio-to-note accuracy.
False alarms were observed on temporal context and planned versus completed
events. No clinician adjudication was available.

## How this differs from the older evidence-cited pipeline

| Aspect | Completed saved-note audit | Older evidence-cited pipeline |
|---|---|---|
| Generated note | Four section strings, already generated | Lists of claims requesting citations during generation |
| Source links | Proposed after generation | Requested in the generated claim representation |
| Support checker | `evidence_audit.py`, GPU-tested on selected notes | `steps.py::verify_claims`, separate implementation |
| Automatic revision | None; original note is preserved | A bounded retry/revision loop is implemented |
| Omission checks | No source-fact recall evaluation | Lexical assertion-aware omission checks exist |
| Training adapter | Existing four-string SOAP adapters generate notes; no verifier adapter | No reliable trained evidence-cited adapter established |

Do not attribute the older pipeline's retry loop, omission detection or dosage
range rules to the v2 saved-note experiment. Today's demonstrated contribution
is the post-generation source-linking and audit workflow, with its limitations.

## Architecture diagram for reports

```mermaid
flowchart TD
    T[Matching transcript: utterances and source IDs] --> L
    N[Original four-section SOAP note] --> S[Fixed spans and note offsets]
    S --> L[Model call 1: select source IDs]
    L --> R[Python: resolve IDs and copy source evidence]
    T --> R
    R --> V[Model call 2: assess support with reasons]
    R --> Q[Python: numeric inventory alerts]
    V --> A[Saved audit record and review flags]
    Q --> A
    A --> H[Clinician review: approval remains pending]
```

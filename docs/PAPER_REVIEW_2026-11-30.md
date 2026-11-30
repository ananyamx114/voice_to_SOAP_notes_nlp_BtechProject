# Review of the 30 November paper draft

Reviewed: the four-page PDF titled *Voice-to-SOAP: A Modular Framework for
Automated Clinical Documentation*. The supplied PDF was read, including the
architecture figure. It was not edited or uploaded. This review concerns that
draft, not an unseen Overleaf revision.

## Overall assessment

Keep this as the base. It reports actual ASR and SOAP results, distinguishes
component experiments from an end-to-end clinical system, explains reused test
data and synthetic references, and does not claim extraction precision without
labels. Its generation table agrees with the completed 200-example records.
Its extraction inventory was recomputed on all 200 dialogues during this review:
1,347 candidates, 278 absent, 416 uncertain, 697 unknown section hints, matching
the draft. [Machine-readable inventory](../results/clinical-extraction-2026-11-30/inventory.json).

The main problem is now currency and focus: Stage 7 is still mostly a format
parser, the contributions omit the executed evidence audit, and the results and
conclusion stop before the work completed on 30 November. Updating the paper's
focus requires adding that experiment, not relabeling old overlap scores as
verification accuracy. Keep the negative findings and clinical limitations.

## Minimum edits, in order

| Location | Required update |
|---|---|
| Abstract, page 1 | Add the post-generation audit and its bounded findings: 308 spans, 49 automatic flags; 20/24 controlled exact verdicts including one false support. Retain the clinical-validation limitation. |
| Introduction contributions, page 1 | Add an implemented source-linked review workflow with exact note offsets, utterance IDs, preserved evidence and explicit unresolved outcomes. Do not claim a novel trained verifier. |
| Related Work, Section II | Add citation quality, fine-grained factual support and post-generation attribution research; distinguish our constrained transcript source and absence of note revision. |
| Figure 1 and caption, page 2 | Stage 7 becomes “Source-linked audit and review.” Include source-ID selection, integrity checks and semantic review, not only format parsing. Mark the automatic audit measured on a small subset; clinician validation remains unmeasured. Preserve a transcript-to-audit evidence path. |
| Section III-C, Stage 7 | Replace the old parser-only description with the actual fixed-span, source-ID, numeric-alert and semantic-check workflow. Distinguish structural validity from semantic support and clinician approval. |
| Section IV, after IV-B | Add a new subsection describing the 24 author-defined controls and ten selected valid saved outputs, unadapted verifier, frozen decoder, selection bias and separate model calls. |
| Section V, after V-C | Add a verification-results subsection and small table. Distinguish 31 non-supported verdicts from 18 additional numeric flags and retain the false support and likely false alarms. |
| Figure 2 / nearby example | The existing figure demonstrates candidate extraction only. Keep it labeled that way; add a compact control example with source, claim, expected verdict and actual model verdict, or a short attributed generated-note excerpt from private returned artifacts. |
| Section VI | Replace “complete source verification remains unmeasured” with a more precise statement: selected source-linked auditing was executed, but accuracy, completeness and clinical factuality remain unvalidated. Add same-model dependence and evidence-selection errors. |
| Section VII | Conclude with measured recognition/generation changes plus an auditable review workflow and its demonstrated failure modes. Avoid a conclusion that only enumerates modules. |

If space is tight, shorten the historical ASR cohort/token-length discussion and
merge repeated modularity statements. Prioritize an audit-method paragraph, its
table and one failure example over additional implementation inventory. The
conference's page limit must be checked separately; this review does not assume
one from the four-page draft.

## Consistent terminology

Use **transcript-conditioned LoRA** and **rule-augmented LoRA** in prose and table
labels. Define their correspondence to DIRECT/HYBRID once for reproducibility.
The latter uses rule-extracted candidates, not clinically verified evidence; do
not call it evidence-grounded generation. The post-generation audit applies to
both approaches.

Use **structured-output validity**, **four-section output**, or **required output
structure** in the abstract, discussion, figure and validation prose. Keep the
serialization details in reproducibility material if needed. Rename the table's
“Valid JSON” column to “Valid output.” ROUGE-L is an offline reference-overlap
metric; it is not the runtime evidence verifier.

## Updated contribution statement

“We implement an utterance-linked post-generation audit that preserves SOAP
text, records note offsets and source evidence, and separates reference integrity,
model-assessed semantic support, numeric review alerts and clinician approval.
We evaluate its behavior with controlled errors and a selected saved-note audit,
reporting failures as well as successful checks.”

This is a defensible engineering/evaluation contribution. A claim that this is
the first source-linked verifier, a newly trained verification model, or a
clinically validated hallucination detector is unsupported. “Hypothesis” should
describe the question tested, not imply that the findings prove it. A suitable
question is: *Can source-linked post-generation review expose inspectable
support decisions and failure modes beyond output-format checks?* The executed
audit addresses inspectability and behavior; it does not establish clinical
error reduction or superiority over alternative verifiers.

## Related work to add

- [ALCE: Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/)
  evaluates citation-oriented generation, including correctness and citation
  quality. Our post-hoc transcript links are not equivalent to demonstrating
  reliable citation generation or clinical attribution accuracy.
- [FActScore](https://aclanthology.org/2023.emnlp-main.741/)
  motivates evaluating support at fine granularity rather than judging an entire
  fluent response as correct. Our deterministic spans are not guaranteed atomic
  facts, and the observed supported fraction is not a validated FActScore.
- [RARR](https://aclanthology.org/2023.acl-long.910/)
  finds attribution after generation and revises unsupported output. Our audit
  uses consultation utterances as its source and preserves the generated note
  without automatic revision. Post-generation attribution therefore has prior
  art; contextual integration and transparent evaluation must carry our claim.

These primary papers were checked on ACL Anthology. Compare tasks and assumptions
explicitly; do not imply that our small control set is a benchmark against them.

Suggested bridging paragraph:

“Citation-oriented generation and fine-grained factuality evaluation motivate
separating source attribution from fluent text generation. ALCE evaluates
generation with citations, FActScore assesses source support for atomic facts,
and RARR retrieves attribution and revises previously generated text. Our work
examines a narrower clinical-documentation setting: source utterances are drawn
from a fixed consultation transcript, generated SOAP text is preserved, and
automated decisions are retained for human review. We evaluate implementation
behavior and failure modes without claiming clinician-validated factuality.”

## Numbers to use exactly

| Evaluation | Result and interpretation |
|---|---|
| Author-defined controls | 24 total; 20 exact expected verdicts, including 3 deterministic structural rejections; semantic-only exact agreement 17/21 |
| Controlled false support | 1 unsupported symptom claim accepted from a doctor's question |
| Other non-matching controls | 3 altered claims marked uncertain rather than their expected unsupported/contradicted label |
| Saved outputs | 10 selected valid notes, 5 per approach; 4 shared encounters; previously malformed notes excluded |
| Fixed spans | 308: 277 model-supported, 23 uncertain, 4 unsupported, 4 contradicted |
| Additional alerts | 18 numeric alerts, all on model-supported spans; 49 distinct spans have any automatic flag |
| Whole-note automatic clearance | 0/10; clinician approval pending for all notes regardless |
| v1 implementation | 7 parse errors + 3 coverage errors on 10 notes; all 10 responses ended at EOS, 582–1,565 output tokens |
| v2 implementation | 10 notes processed, all 308 spans accounted for, no unresolved span verdicts |

Do not describe 277/308 as clinical accuracy, 49 flags as confirmed errors,
four contradicted verdicts as four proven hallucinations, or complete text
accounting as 100% evidence correctness. No clinical labels, omission recall,
evidence-selection recall, error-reduction ablation or independent verifier
baseline were measured. The audit has not run on the full 200 outputs per model.

## Ready-to-use methods text

“Following note generation, we preserve the original four SOAP sections and
partition their text deterministically into spans with section-specific
character offsets. For each span, an unadapted Qwen2.5-7B-Instruct instance
selects up to six relevant utterance identifiers from the matching transcript.
The implementation resolves these identifiers, attaches the complete source
utterances and checks reference integrity. A separate call to the same base
model assesses whether the span is supported, unsupported, contradicted or
uncertain, returning an explanation. Numeric tokens absent from cited utterances
produce additional review alerts. Invalid references and technical failures
remain explicit, and all generated notes remain pending clinician approval.
The audit preserves note text rather than automatically revising it.”

## Ready-to-use experimental-design text

“We evaluated 24 author-defined English controls covering faithful statements,
semantic mutations and malformed citations. Expected labels were fixed before
execution and excluded from model prompts. We separately audited the first five
valid saved outputs in filename order from each generation approach; four
encounters were shared. The verifier used the unadapted full FP16 Qwen2.5-7B
checkpoint with deterministic decoding, seed 42 and a 4,096-new-token limit.
The ten-note audit is exploratory and has no clinician reference labels. Source
identifiers were assigned from the saved transcripts after generation; this is
not an evaluated audio-to-note provenance chain.”

## Ready-to-use results and conclusion text

“The controlled challenge yielded 20 exact expected verdicts out of 24 cases.
One unsupported claim was falsely supported when a doctor's question was treated
as confirmation of a symptom; three other altered claims were marked uncertain.
On ten selected generated notes, the corrected audit processed 308 text spans:
277 were model-supported, 23 uncertain, four unsupported and four contradicted.
Eighteen additional numeric alerts occurred on supported spans, giving 49 spans
with automatic review flags. Inspection also revealed misleading temporal and
planned-versus-completed-event judgments. These outcomes demonstrate an
executable, inspectable review workflow while exposing the limitations of
model-based support judgments. They do not establish clinical accuracy or
reduced hallucination, and every note requires clinician approval.”

For Overleaf fragments, see [PAPER_AUDIT_INSERTS_2026-11-30.tex](PAPER_AUDIT_INSERTS_2026-11-30.tex).
For the exact implementation, see [VERIFICATION_WALKTHROUGH.md](VERIFICATION_WALKTHROUGH.md).

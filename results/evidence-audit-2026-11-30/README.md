# Utterance-linked SOAP audit — 30 November 2026

The post-generation audit completed on two approved V100 32 GB cards using the
full, unquantized Qwen2.5-7B-Instruct base model, without a verifier adapter.
The returned archive was SHA256-verified and its records rechecked locally.
Existing ASR and 200-example SOAP generation scores are unchanged.

## Controlled checks

Twenty-four author-defined English controls produced 20 exact expected verdicts.
All ten faithful controls were supported, all three malformed-citation controls
were rejected, six contradictions and one irrelevant citation were correctly
classified, and three altered claims received uncertain rather than their
expected labels. One unsupported claim was falsely supported.

The important failure is retained in [the synthetic example](synthetic-false-support.json):
the only source was the doctor's question, “Do you have chest pain?”, but the
verifier supported “Patient reports chest pain.” Its explanation incorrectly
treated the question as evidence of the patient's answer. The automatic clear
flag was also true for this control. Citation existence, exact quotation and
model agreement therefore do not establish factual support.

The 20/24 result includes three deterministic structural rejections. For semantic
cases alone, exact agreement was 17/21. These are debugging controls with
author-specified labels, not independent clinical accuracy or a representative
medical benchmark. Three uncertain outcomes are review flags, not exact matches.

## Saved-note audit

Five valid saved outputs per generation approach were selected in filename order.
Four encounters are shared; the complete five-note cohorts are not paired.
Previously invalid generations are excluded from this convenience subset;
retain the full-test validity results (186/200 transcript-conditioned and
167/200 rule-augmented) when discussing generation performance.

| Model-assessed outcome | Transcript-conditioned (DIRECT) | Rule-augmented (HYBRID) | Total |
|---|---:|---:|---:|
| Notes | 5 | 5 | 10 |
| Fixed text spans | 145 | 163 | 308 |
| Supported | 133 | 144 | 277 |
| Uncertain | 8 | 15 | 23 |
| Unsupported | 2 | 2 | 4 |
| Contradicted | 2 | 2 | 4 |
| Numeric alerts | 8 | 10 | 18 |
| Spans with any automatic review flag | 20 | 29 | 49 |
| Notes clearing all automatic checks | 0 | 0 | 0 |

All 18 numeric alerts occurred on spans the model called supported, so the
numeric and non-supported groups are disjoint in this run: 31 semantic flags
plus 18 numeric alerts give 49 flagged spans. Numeric alerts are lexical
mismatches, including possible equivalent representations, not verified dose
errors. All ten notes remain pending clinician approval.

These counts describe **verifier behavior**, not 277 proven-correct facts or four
proven contradictions. Local textual inspection revealed likely false alarms
involving habitual versus current symptoms and planned tests versus documented
results. These observations are qualitative and not clinician-adjudicated
error-rate estimates. The same base model proposes source IDs and judges support;
correlated errors and missed contradictory context remain possible. Do not rank
generation quality or claim statistical improvement from this selected subset.

## Implementation failure and correction

The original whole-note linker failed on all ten notes: seven response-parsing
errors and three text-coverage errors. All ten saved responses ended with EOS,
using 582–1,565 generated tokens, below the 4,096-token cap. Thus these failures
were not observed output-budget exhaustion. Preserve that unsuccessful run.

The corrected interface partitions note text in Python, saves exact offsets,
and asks the model only for source IDs per span. Full source utterances are
copied by Python, then supplied to a separate semantic call. All 308 spans were
accounted for with no unresolved verdicts. Coverage and source-quote integrity
are properties of the implementation, not measured clinical performance.
Spans can contain compound assertions or abbreviation fragments; they are not
guaranteed atomic clinical facts. Model calls and final records are recoverable.

## Suggested report wording

We implemented an utterance-linked post-generation audit that preserves generated
SOAP text, associates fixed text spans with source utterance identifiers, checks
reference integrity, and records semantic review decisions and numeric alerts.
On ten selected valid generated notes, the audit processed 308 spans and flagged
49 for further review. A separate 24-case controlled challenge achieved 20 exact
expected verdicts but exposed a false support when a question was mistaken for
a confirmed symptom. These results demonstrate executable provenance and review
mechanisms while identifying limitations of model-based verification; they do
not establish clinical validity. Clinician approval remains required.

Use the workflow and observed failure analysis as the contribution. Novelty
requires comparison with prior work; neither utterance IDs alone nor a model's
support verdict proves novelty or factual correctness. This experiment attaches
IDs after text generation and does not demonstrate original audio-to-note
timestamp preservation or evaluate source-fact omissions.

## Reproduction and evidence

- [Implementation and exact server commands](../../docs/EVIDENCE_AUDIT.md).
- [Recomputed aggregate counts](summary.json).
- [Pinned model, code/cohort hashes and backup provenance](provenance.json).
- Original source: `7ef470a`; fixed-span source: `03fa0f7`.
- Both runs: seed 42, deterministic generation, FP16 SDPA, maximum 4,096 new tokens.
- Raw dialogues, generated notes, prompts, responses, execution logs and backup
  archive remain private. Only aggregate evidence and the synthetic control are
  published. No new training or ASR inference was performed.

# Utterance-linked post-generation audit

[Completed 30 November results](../results/evidence-audit-2026-11-30/README.md)
include the failed v1 linker, corrected v2 audit, false support and likely false
alarms. Read their limitations before quoting verifier counts as findings.

## 30 November correction: fixed note spans (v2)

The first server run completed the 24 controlled cases with 20 exact expected
verdicts and one false support (a question treated as confirmed symptoms).
Three non-matching verdicts were uncertain. On the ten saved notes, all ten
whole-note linking attempts failed: seven parsing errors and three text-coverage
errors. Sampled responses ended at EOS below the output limit. Do not describe
those failures as unsupported clinical claims, or assume token exhaustion caused
them. These observations were supplied in the server logs; preserve their files.

`--note-linking fixed-spans-v2` fixes the linking interface without changing the
semantic-verifier prompt. Python now splits each section into immutable spans
and saves their original character offsets. Newlines and sentence whitespace
before capital letters define boundaries; decimal points are retained. Spans
may still be compound assertions or abbreviation fragments, not clinical atoms.
The model selects up to six source IDs for one span at a time; Python copies
the full raw utterances as evidence. Exact quote matching in this mode is an
integrity check by construction, **not measured quotation-generation accuracy**.
Full-text coverage is also by construction, not a model-performance result.

Malformed links fail per span rather than discarding the whole note. Unknown
IDs remain errors, empty selections remain missing evidence, and model failures
remain unresolved. All units stay in the audit. Prompt/response caching allows
interrupted notes to reuse completed model calls. Malformed cached responses
remain failures; no silent retry changes a result. Each completed span prints
`SPAN_AUDITED` so progress is visible during a note. Every note still requires
clinician approval. The previously demonstrated question error remains a known
semantic limitation; this change does not establish that it has been fixed.

After pulling the fix, use **new** output directories and logs. Do not rerun or
overwrite `.local/verification/notes` or `.local/verification/challenge` with
changed code. No model download is needed:

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 .venv/bin/python -u \
  scripts/qwen7b/audit_evidence.py --mode notes --note-linking fixed-spans-v2 \
  --input .local/verification/notes.jsonl --shard 0 --shards 2 \
  --output .local/verification/notes-v2 \
  >> .local/verification/notes-v2-0.log 2>&1
```

Run shard 1 on physical GPU 3 in a separate tmux window with log
`notes-v2-1.log`. Once both finish:

```bash
.venv/bin/python scripts/qwen7b/summarize_evidence.py \
  --input-root .local/verification/notes-v2 \
  --output .local/verification/notes-v2-summary.json
```

The sections below describe the original v1 protocol and evaluation context.

This is a separate audit stage for the completed four-section Qwen experiments.
It preserves the generated note, proposes source links after generation, checks
those links, and requests a semantic judgment from the unadapted full FP16 pinned
Qwen2.5-7B-Instruct. It is not a newly trained verifier or an evidence-cited SOAP
adapter. The existing evidence-cited pipeline remains separate.

Use **transcript-conditioned generation** for the experiment previously called
DIRECT and **rule-augmented generation** for HYBRID in report prose. Keep the old
directory names for reproducibility. Rule candidates are not verified facts.

## What the audit checks

1. Preserve the original dialogue and section text. Assign stable IDs to source
   lines with the existing dialogue parser; retain supplied raw utterances, IDs,
   speaker roles and timestamps when using the Python API directly.
   Saved text-only Qwen experiments acquire IDs at this bridge; they do not
   establish preservation of original ASR timestamps or audio-level provenance.
2. Ask the linker for short contiguous note spans and exact source quotations.
   Require all section text to be accounted for, in order, without rewriting.
   This checks text coverage, not atomicity or completeness against the source.
3. Resolve every cited utterance ID and require each quotation to occur exactly
   in its raw text. Store quote offsets (first exact occurrence). Missing IDs,
   invented quotations and absent citations fail before semantic checking.
4. Supply the claim and **full cited utterances**, including roles, to a separate
   model call. Record supported, unsupported, contradicted, uncertain, or an
   unresolved technical failure. Questions, uncertainty, temporal context,
   negation and compound claims are explicitly covered in the instructions.
5. Flag numeric tokens absent from cited utterances for review. This lexical
   rule can flag equivalent units or number words and cannot validate doses.
6. Retain raw model responses, prompts, claims, exact source spans, failures,
   pinned model revision and code/cohort hashes. Never silently rewrite a note.
   **Every note remains pending clinician approval.**

Citation existence and exact quotation do not establish entailment. The linker
and judge use the same base model with different calls: their errors can be
correlated. A supported verdict is a model judgment relative to the transcript,
not clinical truth. The audit cannot recover a source fact lost by ASR, validate
medical appropriateness, or certify clinical safety. Full utterance context is
provided, but no guarantee of correct negation scope follows from a prompt.

## Fixed evaluation plan

The first evaluation contains 24 author-defined English controls: 10 faithful
claims, 10 mutations (dose, negation, uncertainty, questions, history, frequency,
unsupported tests, compound assertions, speaker attribution and allergy), three
structural failures, and one valid but irrelevant citation. Expected labels are
specified before model execution and excluded from model prompts. Report the
confusion counts and false supports, with structural and semantic cases clearly
distinguished. These are software challenge cases, not clinician annotations or
an untouched medical benchmark; no accuracy result exists before execution.

The second evaluation selects the first five valid saved outputs in filename
order from each available generation stage. It examines real saved model outputs
without regeneration. Report coverage failures, verdict counts and examples, not
precision/recall or clinical accuracy: no clinician-labeled evidence is available.
This convenience subset excludes previously malformed outputs by design; preserve
the published 200-case validity rates alongside it and disclose that exclusion.
Keep test reuse explicit. Do not tune against these controls and then present
them as independent evaluation. Source-fact omissions require separate review.

## Server run (two approved V100 cards)

Use a project-owned environment, `tmux`, and private `.local/` output directories.
Do not use GPUs belonging to others. The following assumes physical 2 and 3 are
approved. Each process sees exactly one physical card as logical `cuda:0`.

Install the tested inference stack described in `TEAM_SETUP.md`; this runner
needs torch 2.11.0 CUDA12.6, transformers 4.57.6, accelerate 1.16.0 and the hub
dependency. It does not require training adapters or Whisper weights. Cache the
complete public base checkpoint once (roughly 15 GB; network time varies):

```bash
export HF_HOME="$PWD/.local/huggingface"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python scripts/qwen7b/audit_evidence.py --download-only
```

In separate tmux windows, run the two challenge shards:

```bash
CUDA_VISIBLE_DEVICES=2 python -u scripts/qwen7b/audit_evidence.py \
  --shard 0 --shards 2 --output .local/verification/challenge \
  > .local/verification/challenge-0.log 2>&1
```

```bash
CUDA_VISIBLE_DEVICES=3 python -u scripts/qwen7b/audit_evidence.py \
  --shard 1 --shards 2 --output .local/verification/challenge \
  > .local/verification/challenge-1.log 2>&1
```

Once both finish:

```bash
python scripts/qwen7b/summarize_evidence.py \
  --input-root .local/verification/challenge \
  --output .local/verification/challenge-summary.json
```

For saved-note auditing, prepare private inputs where the saved encounters are
available (directories are examples; use actual restored locations):

```bash
python scripts/qwen7b/prepare_audit_inputs.py \
  --records data/outputs/dgx-qwen7b-soap-evaluation/direct/encounters \
            data/outputs/dgx-qwen7b-soap-evaluation/hybrid/encounters \
  --per-stage 5 --output .local/verification/notes.jsonl
```

Transfer that private input to the server. Reuse the shard commands with
`--mode notes --input .local/verification/notes.jsonl` and a **new** output
directory `.local/verification/notes`. Do not run note auditing concurrently
with the challenge on the same cards. Logs and intermediate records are private.

Runs save completed cases atomically and can resume with identical commands.
Changed code, cohort or generation protocol requires a fresh output directory;
the run guard rejects mixing results. Each shard locks against duplicate starts.
Technical failures remain in denominators as unresolved; reruns do not silently
replace them. The Linux server runner uses POSIX file locks.

## Report handoff after execution

Describe the contribution as an **implemented, auditable verification workflow**,
with the evaluation scope above. Present a diagram from utterance IDs through
claim linking, reference/quotation checks, semantic review and clinician review.
Show one faithful claim and one flagged error with their source utterances and
reasons. Publish only reviewed aggregate counts and safe synthetic examples;
never raw clinical dialogues, private predictions or credentials. Use
"structured-output validity" in discussion; keep exact serialization details in
technical reproduction notes. Do not claim novelty over prior work without a
literature comparison, or claim clinical validation without clinician labels.

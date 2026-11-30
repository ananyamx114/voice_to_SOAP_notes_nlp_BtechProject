# Single-encounter audio-to-SOAP demonstration

This is an illustrative integration run, not an independent benchmark. Select
one complete English consultation before generation and disclose the selection.
Do not choose or edit outputs to guarantee a clean audit. All generated notes
remain pending clinician approval, even if automatic checks clear.

Selected input for the 30 November work: BeTraC official dev
`betrac-dev-dialog_0060_0121`, a complete synthetic dry-eye consultation lasting
240.85 seconds. It was selected for English language, focused clinical topic
and shorter length among the two locally available BeTraC dev consultations.
It has been inspected/evaluated before; it is not an untouched test case.

The local laptop has 8 GB RAM and approximately 6 GB free disk at preflight.
Full Whisper Large-v3 is cached and MPS compute was checked. The full FP16
Qwen7B model cannot fit its current disk/memory budget. The user authorized
Kaggle for full-precision Qwen generation and auditing, with local audio stages.
Do not substitute a reference transcript, cached generated note, smaller model
or quantization and describe it as the requested run.

## Audio preparation and ASR

Use the full pinned Whisper Large-v3 and selected epoch-12 ASR adapter from the
verified recovery package. Restore this adapter privately; do not commit it.
Review its metadata and SHA256 against the published ASR provenance. Do not
resume old training jobs; this is inference only. Keep models sequential in
memory on low-RAM computers.

```bash
export HF_HOME="$PWD/data/models/huggingface"
export HF_HUB_OFFLINE=1
.venv/bin/python scripts/prepare_audio_demo.py \
  --manifest data/processed/betrac-smoke/audio_manifest.csv \
  --encounter betrac-dev-dialog_0060_0121 \
  --outdir .local/audio-demo-20261130

.venv/bin/python -u -m voice_to_soap.asr_component \
  --config configs/asr-large-v3.yaml \
  --manifest .local/audio-demo-20261130/audio-only.csv \
  --vad-dir .local/audio-demo-20261130/vad \
  --adapter .local/audio-demo-20261130/asr-adapter \
  --outdir .local/audio-demo-20261130/asr \
  --device mps --resume
```

The preparer uses only the selected audio. Its exported manifest leaves both
transcript and reference-note fields empty. It creates mono 16 kHz PCM audio
and real Silero VAD intervals while preserving the original audio. The ASR
component retains word timestamps and shifts VAD-region offsets back to the
source timeline. Current public decoding uses beam 1 and full-recording
sequential decoding, matching the published repeated-benchmark setup.

The completed local ASR pass produced 707 timestamped chunks from this 240.85 s
recording in 172.88 s, with no timestamp warnings. No reference text was supplied
to the ASR run, so its runtime summary does not report a WER score.

## Remaining integration and reporting

Install the real acoustic diarization backend separately, preserving the ASR
environment. This environment needs its own Hugging Face access to the gated
Community-1 model; the user has previously accepted access on their own account.
Reuse the existing local credential store through `HF_HOME`; do not copy tokens
into Git or cloud datasets.

```bash
python3 -m venv .local/diarization-demo-venv
.local/diarization-demo-venv/bin/python -m pip install \
  -r requirements-diarization-demo.txt

HF_HOME="$PWD/data/models/huggingface" \
  .local/diarization-demo-venv/bin/python scripts/demo_diarize.py \
  --audio .local/audio-demo-20261130/prepared.wav \
  --output .local/audio-demo-20261130/diarization.json
```

`scripts/demo_qwen.py` runs the selected transcript-conditioned Qwen7B adapter
and audit on two T4 cards with full FP16 weights split across the cards. It
disables the SOAP adapter for role assignment and evidence auditing, retaining
the unadapted verifier. Note generation has a declared 2,048-new-token budget;
role/link/judge calls have 1,024. These differ from the 200-example experiment's
1,024-token note budget and the earlier audit runner's 4,096-token cap. Do not
mix their outputs or claim identical experiment protocols. Inference failures
are preserved rather than repaired or excluded. No training takes place.
The linker prompt retains every source utterance's ID, role, speaker and raw
text, but omits redundant normalized copies, word-ID lists and timestamps. Those
fields remain in the saved source records and audit artifacts. This is context
compaction, not text truncation; the initial full metadata payload exceeded the
demo's 16,384-token input-plus-output budget.
The first cloud role-assignment attempt generated an overlong multi-speaker
evidence list and exhausted its 1,024-token output limit. The corrected role
interface handles one speaker at a time and accepts at most three same-speaker
evidence IDs. Malformed or ungrounded role assignments remain unknown rather
than aborting the note pipeline or borrowing reference roles. The failed attempt
is retained privately and does not count as a successful demonstration.

The next attempt assigned both roles and generated a genuine four-section note,
but the 5k-token all-source linker exceeded T4 activation memory despite splitting
full FP16 weights across two cards. Its 23 unresolved audits and unchanged note
are preserved. The corrected audio-demo linker processes **all** source records
in 24-utterance pages, combines candidate IDs, and selects at most six final
sources. This is a separate paged retrieval protocol, not a rerun of the earlier
ten-note audit protocol. It does not truncate or filter the original transcript.
The note and roles can be resumed unchanged with `--resume-generated` after
checking input hashes, source records, adapter identity and original generation.
An audit with unresolved technical failures is marked `audit_incomplete`, not
presented as the completed report example. No clean verdict is guaranteed.
Paged selection initially removed the memory failure but returned bare empty
arrays for irrelevant pages. The selector now explicitly requests the empty
object form, and accepts only a bare **empty** array as an unambiguous no-evidence
selection, recording that serialization normalization. Non-empty arrays and
invalid IDs remain failures. Raw responses are retained, and semantic verdict
parsing is not relaxed. Original generated note text remains unchanged.
The paged selector permits one bounded formatting retry for invalid counts,
duplicate/off-page IDs or malformed responses. It retains the same source and
span and records the initial error; a second violation remains unresolved.
It does not retry unfavorable semantic verdicts or rewrite the generated note.

The intended continuation is acoustic diarization, speaker-role interpretation,
source-linked utterance construction, candidate extraction, the trained
transcript-conditioned Qwen7B adapter, and the post-generation evidence audit.
Source IDs must be retained between these stages, with explicit mappings back
to ASR words and audio times. Speaker labels must come from the actual audio
and role interpretation, not the reference dialogue. Unknown/ambiguous roles
must stay visible. The frozen reference can be used afterward for separately
labeled analysis, never as an inference input.

Build the source records without reading reference transcripts:

```bash
.venv/bin/python scripts/build_demo_utterances.py \
  --asr .local/audio-demo-20261130/asr/betrac-dev-dialog_0060_0121/asr.json \
  --diarization .local/audio-demo-20261130/diarization.json \
  --outdir .local/audio-demo-20261130
```

The builder checks word identities and real timestamps, assigns canonical `W`
word IDs and `U` grouped-utterance IDs, and records every contributing word ID.
It retains uncertain speaker assignments rather than borrowing gold labels.
The selected full SOAP adapter is distributed privately or reproduced using the
published training scripts; never substitute a different task/base adapter.
On the GPU host, with the verified adapter and only these source records:

```bash
python scripts/demo_qwen.py --utterances utterances.pre-role.json \
  --adapter /path/to/verified/direct/selected-adapter --outdir demo-output
```

After returning and verifying all cloud outputs, render the executed case:

```bash
.venv/bin/python scripts/render_audio_demo.py \
  --local-root .local/audio-demo-20261130 \
  --cloud-root /path/to/verified/demo-output \
  --outdir .local/audio-demo-20261130/report
```

This creates a private Markdown report, evidence-link CSV, aggregate summary and
self-contained HTML audio viewer. Clicking source IDs seeks to their original
audio time. It requires completed outputs and retains the pending-approval
label. It cannot manufacture a successful run or a clinical approval decision.

At publication of this preparation workflow, that single-encounter continuation
has **not yet completed**. Real diarization dependencies/model assets and cloud
inference must be verified. Keep stage status and limitations explicit. The
existing ten-note audit is not evidence that this audio example has succeeded.

Store raw audio, transcripts, notes, cloud assets and run logs privately. Publish
reviewed aggregate provenance and a clearly labeled example handoff only after
actual execution. Never include credentials in a cloud input bundle.

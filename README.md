# Voice-to-SOAP

A modular clinical-documentation research project: consultation audio → timestamped
transcript → SOAP draft → source-linked evidence audit. English, Hindi and Marathi
ASR were evaluated; integrated audio-to-note execution was demonstrated on one
previously inspected synthetic English consultation.
**Every generated note requires clinician approval.**

## Start here

- [Final report, paper and presentation](reports/README.md)
- [Results index](results/README.md), including regressions and limitations
- [Complete working audio example](results/audio-demo-2026-11-30/WORKING_EXAMPLE.md)
- [Installation and personal account setup](docs/TEAM_SETUP.md)
- [Documentation map](docs/README.md)
- [Trained adapters, backups and restoration](docs/ARTIFACTS_AND_RESTORE.md)

## Architecture

```text
Audio preparation / Silero VAD
  → Whisper Large-v3 + multilingual LoRA
  → acoustic speakers / role interpretation
  → utterance records with word IDs and source timestamps
  → optional rule-based clinical candidates
  → Qwen2.5-7B + task-specific SOAP LoRA
  → fixed-span source linking, support judgments and numeric flags
  → clinician review
```

Prepared transcripts enter at the utterance stage. Transcript-only and
fact-augmented generation use separate trained adapters with matching data
partitions. Candidate facts are not verified clinical facts. The post-generation
auditor preserves the note and uses unadapted Qwen7B.

## Recorded results

| Experiment | Result | Scope |
|---|---|---|
| Whisper repeated 71-recording benchmark | FLEURS Hindi WER 34.80% → 24.54%; Marathi 81.44% → 50.41% | Four groups improved, two regressed; not independent clinical validation |
| Qwen7B, 200 synthetic reference-transcript cases | Failure-aware section ROUGE-L: pretrained 0.2298; transcript-only 0.4295; fact-augmented 0.3783 | Validity 98%, 93%, 83.5%; overlap is not clinical correctness |
| Ten selected valid saved notes | 308 spans; 49 distinct review flags | Automated labels without clinician gold |
| Author-defined verifier controls | 20/24 expected verdicts; one false support | Diagnostic controls, not clinical accuracy |
| Single audio demonstration | WER 6.38%; 23 model-supported spans; one numeric formatting alert | Full path executed; clinician approval pending |

Read [experiment-specific results](results/README.md) for protocols and provenance.
Whisper epoch 12 is selected; training is paused at update 4100. The expanded
22.42-hour cohort was prepared, not trained for these results.

## Setup

Use Python 3.12 as the tested local starting point; the recorded DGX environment
used Python 3.11. Create an environment per machine and inspect actual OS/RAM/GPU
before selecting dependency builds or running full models.

macOS/Linux:

```bash
python3 scripts/project.py system
python3 scripts/project.py setup
source .venv/bin/activate
python scripts/project.py check
python scripts/project.py test
```

On Windows use `py -3.12` instead of `python3`, then activate with
`.\.venv\Scripts\Activate.ps1`. The launcher selects the local interpreter.

Development tests do not download models or establish accuracy. Real ASR uses
setup profile `asr`; training uses `asr-training`; VAD uses `vad`. Diarization has
a separately documented environment. Select GPU-compatible PyTorch per host.
See [team setup](docs/TEAM_SETUP.md).

## Run and reproduce components

| Task | Entry point / instructions |
|---|---|
| Dataset downloads and authentication | [Resource guide](docs/ASR_RESOURCES.md), [team setup](docs/TEAM_SETUP.md) |
| Full Whisper inference | `python scripts/project.py asr-run --help`; [ASR runbook](docs/COMPONENT_02_ASR.md) |
| ASR alignment, training and comparison | `asr-align`, `asr-train`, `asr-compare`; [training guide](docs/ASR_LORA.md) |
| Rebuild BeTraC-2000 targets | [Preparation](docs/BETRAC_2000_MIGRATION.md) |
| Qwen7B training and evaluation | [Qwen scripts](scripts/qwen7b/README.md) |
| Post-generation audit | [Evidence audit](docs/EVIDENCE_AUDIT.md) |
| Recorded end-to-end example | [Demo runbook](docs/AUDIO_TO_SOAP_DEMO.md) |
| Rules and heuristic target mapping | [Project rules](docs/PROJECT_RULES.md) |

Real runs require base downloads, matching adapters, data and sufficient compute.
A clone does not include them. Accept gated-model terms using your own account.

## Repository layout

```text
src/voice_to_soap/  Processing, training, evaluation and audit implementation
scripts/           Portable launchers and experiment tools
configs/           Shared settings without machine-specific runtime paths
tests/             Software tests; model calls mocked where appropriate
docs/              Runbooks, methodology and restoration instructions
docs/archive/      Historical development notes and venue research
results/           Result tables, provenance, figures and the working example
reports/           Unmodified final report, paper and presentation PDFs
datasets/          Dataset instructions, attribution and checksum records
data/              Lookup tables and manifest template; downloaded data ignored
```

## Scope and attribution

Whisper, Qwen, Silero, pyannote and LoRA are upstream models/methods. Our work is
adaptation, controlled evaluation and the source-linked review workflow. Preserve
[BeTraC attribution](datasets/betrac_2000/SOURCE_DATASET_CARD.md) and
[ACI-Bench attribution](results/aci-bench-pilot/README.md).

The older evidence-cited claim-schema pipeline and ACI-Bench pilot remain for
reproduction. Their schemas/adapters are separate from the tested four-string
Qwen task. Terminology, dose-range and translation hooks are not clinically
validated features. Root PROJECT_GUIDE.md remains the original user-supplied guide.

Credentials, corpora, raw execution outputs, base weights and environments are
excluded from the current Git tree. User-authorized model backups are separate
Release assets. Earlier Git history still contains previously committed dataset
artifacts; this cleanup does not rewrite shared history. For development history
see [the archived README](docs/archive/README_DEVELOPMENT_HISTORY.md).

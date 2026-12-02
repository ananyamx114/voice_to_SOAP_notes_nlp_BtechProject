# Artifact preservation and restoration

Finalization date: 2 December 2026. Git contains source, configuration, tests,
documentation, shareable results and final academic PDFs. Downloaded corpora,
base models, credentials and execution environments are not required in Git.

## Trained models on GitHub

User-authorized model backup is distributed as an attachment to
[the completion Release](https://github.com/ananyamx114/voice_to_SOAP_notes_nlp_BtechProject/releases/tag/project-completion-2026-12-02).
This repository and its published Release assets are public. Source datasets
and credentials are not included in the trained-model archive.

Download `voice-to-soap-trained-models-2026-12-02.tar.gz`,
`trained-models.inventory.json` and `SHA256SUMS` from that Release.
The checksum and every member must pass before extraction:

```bash
python3 scripts/verify_release_archive.py /path/to/voice-to-soap-trained-models-2026-12-02.tar.gz /path/to/trained-models.inventory.json
```

The verifier reads bytes without loading PyTorch pickle files. Restore from
the repository root after verification (macOS/Linux):

```bash
tar -xzf /path/to/voice-to-soap-trained-models-2026-12-02.tar.gz
```

The archive contains:

- Whisper selected epoch-12 LoRA and metadata under
  `data/outputs/asr-lora-experiment-run3/training/best-adapter/`.
- Latest update-4100 recovery state and selected epoch-12 optimizer checkpoint.
- Qwen transcript-only (`direct`) and fact-augmented (`hybrid`) selected
  adapters and final update-4800 checkpoints under
  `data/outputs/dgx-qwen7b-soap/`.
- Historical aggregate validation metrics and exact recorded configuration.

The same Release also supplies
`voice-to-soap-historical-asr-adapters-2026-12-02.tar.gz` and
`historical-adapters.inventory.json`, preserving the three available earlier
ASR adapters: Run 1, expanded Run 2 and the English-validation-selected adapter.
Verify this second archive with the same verifier before extracting it. Earlier
optimizer histories are not needed to use those selected adapters and are not
included in that historical adapter asset.

Load serialized optimizer states only from trusted, verified artifacts. Historical
machine paths inside original metadata are provenance, not portable configuration.
Base models and data must be downloaded/reconstructed separately. Weights alone
do not reconstruct aligned audio, training manifests or a bitwise-identical
cross-device training continuation.

## Base-model compatibility

| Adapter | Required base revision |
|---|---|
| Whisper Large-v3 | `openai/whisper-large-v3@06f233fe06e710322aca913c1bc4249a0d71fce1` |
| Qwen four-string SOAP | `Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28` |

Whisper uses rank16/alpha32/dropout0.05, encoder/decoder q/v projections.
Qwen uses rank8/alpha16/dropout0.05 and q/k/v/o projections. Qwen adapters are
task-specific: do not attach them to the older cited-claim-schema pipeline.
The post-generation semantic auditor uses unadapted Qwen, not a SOAP adapter.
Upstream base-model and dataset terms still apply.

## Data restoration

- [ASR resources](ASR_RESOURCES.md) lists original pinned sources, authentication
  and download commands. [Training](ASR_LORA.md) explains accepted alignment.
- [BeTraC-2000 preparation](BETRAC_2000_MIGRATION.md) reconstructs the deterministic
  selected corpus from the official source. The former committed `prepared.zip`
  was removed from the current tree; its checksum record remains historical.
- [ACI-Bench attribution and reproduction](../results/aci-bench-pilot/README.md)
  explains the earlier pilot. Prepared corpus/prediction JSONL files are no
  longer included in the current tree; aggregate negative results remain.
- Gated pyannote access requires each user to accept terms individually.

Existing Git history retains previously committed corpora. No force push or
history rewrite was performed. A fresh clone can therefore still download those
historical Git objects even though the current tree excludes the files.

## What may be removed locally

After the Git push and remote Release byte verification succeed, downloaded
base-model caches, virtual environments and redundant cloud-session staging
copies can be recreated. The latest selected/recovery model files are in the
Release; earlier unreleased experiment artifacts and private raw evaluation
records are not automatically preserved by that model-only archive.

The current cleanup preserves local originals under ignored directories until
the user requests final laptop removal. Do not delete unrelated Hugging Face
caches, global credentials, other projects or Downloads. Before deleting this
workspace, retain any private raw predictions/audio, additional checkpoints or
unpublished notes that you personally want beyond the released assets.

Original local copies relocated out of the current versioned tree are under
`.local/project-finalization/removed-from-versioned-tree/`. This is a local
holding area, not an off-machine backup. Final academic PDFs are preserved in
`reports/` without editorial changes, with their checksums and known caveats.

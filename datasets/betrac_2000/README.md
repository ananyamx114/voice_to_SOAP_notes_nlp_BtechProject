# BeTraC-2000 preparation and attribution

The source corpus and generated dataset ZIP are not included in the current
Git tree. Rebuild the 1,600/200/200 internal split from the official synthetic
BeTraC training source using the pinned configuration and existing builder:

```bash
PYTHONPATH=src python -m voice_to_soap.betrac_dataset
```

See [full preparation instructions](../../docs/BETRAC_2000_MIGRATION.md),
[configuration](../../configs/betrac_2000.json), and
[restoration](../../docs/ARTIFACTS_AND_RESTORE.md). The builder downloads official
training shards into ignored storage, checks data and sequence limits, retains
original references and mapping warnings, and refuses partial substitute splits.
It needs suitable dependencies, disk space and the pinned tokenizer.

The existing `prepared.zip.sha256` is the historical checksum of the former
prepared archive. It is not an automatic download URL or a promise that a new
ZIP's container bytes match. Validate reconstructed splits against their manifest.
The Qwen DGX helper expects a locally obtained/recreated archive under that name;
see its runbook for this explicitly private input contract.

Source: BeTraC/betrac-2026 revision
96f7b94e662dac0d1394cfdf55e8b8ae81422663, CC BY 4.0. Preserve
[SOURCE_DATASET_CARD.md](SOURCE_DATASET_CARD.md) and its Labrak et al.
(Interspeech 2026) attribution. Our processing selects eligible encounters,
shuffles/splits with seed42, converts speaker labels and heuristically maps
reference notes into four SOAP fields. These are not clinician gold labels.

# Final academic deliverables

Archived without editing on 2 December 2026:

- [Final report](final-report.pdf)
- [Final paper draft](final-paper.pdf)
- [Final presentation](presentation.pdf)

[SHA256 manifest](manifest.json) records the exact supplied files. These PDFs
are academic deliverables; implementation and verified result artifacts are
authoritative when wording differs.

Known discrepancies: executed Qwen7B training targets q/k/v/o projections, not
query only. Whisper Run 3 has early-stopping patience 3, not three total epochs;
epoch 12 was selected after validation through epoch 14. The chest-pain control
was incorrectly accepted by the verifier; evaluation exposed the failure.
Reference notes, not transcripts, were mapped into SOAP targets. No clinician
approval is established.

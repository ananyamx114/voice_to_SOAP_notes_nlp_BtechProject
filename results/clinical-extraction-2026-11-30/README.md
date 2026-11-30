# Recomputed clinical candidate inventory

The unchanged `extract_clinical_facts` implementation was rerun on the 200 saved
BeTraC internal-test dialogues during the paper review. This is a CPU-only rule
inventory, not new model generation or clinical validation.

It reproduces the draft's 1,347 candidate mentions, 278 absent and 416 uncertain
assertion assignments, and 697 unknown SOAP-section hints. See
[inventory.json](inventory.json) for all categories, section counts and source
hashes. No clinician gold labels exist, so precision, recall, F1 and correct
assertion rates cannot be inferred. Raw source dialogues and candidates remain
private.

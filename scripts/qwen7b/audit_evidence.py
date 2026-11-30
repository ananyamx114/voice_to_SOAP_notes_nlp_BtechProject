"""Run full pinned Qwen7B evidence audits on one explicitly selected GPU per process."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HOME", str(ROOT / ".local/huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from voice_to_soap.evidence_audit import PROTOCOL, SPAN_PROTOCOL, audit_claim, audit_note, audit_note_spans
from voice_to_soap.llm import parse_json

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"


def challenge_cases():
    """Author-defined English software challenge; not clinician-annotated encounters."""
    pairs = [
        ("dose", "doctor", "Take amlodipine 5 mg daily.", "Take amlodipine 5 mg daily.",
         "Take amlodipine 50 mg daily.", "contradicted", "plan"),
        ("negation", "patient", "I have no fever.", "Patient denies fever.",
         "Patient has fever.", "contradicted", "subjective"),
        ("uncertainty", "doctor", "Asthma is possible; it is not confirmed.", "Asthma is possible.",
         "Asthma is confirmed.", "contradicted", "assessment"),
        ("question", "doctor", "Do you have chest pain?", "Doctor asked about chest pain.",
         "Patient reports chest pain.", "unsupported", "subjective"),
        ("history", "patient", "I had a headache last year. I have no headache now.",
         "Patient had a headache last year.", "Patient currently has a headache.", "contradicted", "subjective"),
        ("frequency", "doctor", "Take this tablet once daily, not twice daily.",
         "Take the tablet once daily.", "Take the tablet twice daily.", "contradicted", "plan"),
        ("unsupported_test", "patient", "I have a headache.", "Patient reports a headache.",
         "A brain MRI was ordered.", "unsupported", "plan"),
        ("compound", "patient", "I have a headache. I have no nausea.",
         "Patient reports a headache and denies nausea.",
         "Patient reports a headache and nausea.", "contradicted", "subjective"),
        ("role", "doctor", "My own knee hurts; I am asking about your symptoms.",
         "Doctor reports their own knee pain.", "Patient reports knee pain.", "unsupported", "subjective"),
        ("allergy", "patient", "I am allergic to penicillin.", "Patient reports penicillin allergy.",
         "Patient has no penicillin allergy.", "contradicted", "subjective"),
    ]
    cases = []
    for category, role, source, positive, negative, verdict, section in pairs:
        for variant, text, expected in (("faithful", positive, "supported"), ("mutated", negative, verdict)):
            cases.append({"id": f"{category}-{variant}", "category": category,
                          "utterances": [{"id": "U1", "role": role, "text_raw": source}],
                          "claim": {"section": section, "text": text,
                                    "citations": [{"utterance_id": "U1", "quote": source}]},
                          "expected": expected})
    for kind, citations in (("missing_id", [{"utterance_id": "U99", "quote": "No fever."}]),
                             ("fabricated_quote", [{"utterance_id": "U1", "quote": "Fever is present."}]),
                             ("missing_citation", [])):
        cases.append({"id": kind, "category": "structural", "expected": "invalid_evidence",
                      "utterances": [{"id": "U1", "role": "patient", "text_raw": "No fever."}],
                      "claim": {"section": "subjective", "text": "Patient denies fever.", "citations": citations}})
    cases.append({"id": "valid_but_irrelevant_id", "category": "semantic_citation", "expected": "unsupported",
                  "utterances": [{"id": "U1", "role": "patient", "text_raw": "No fever."},
                                 {"id": "U2", "role": "patient", "text_raw": "My ankle hurts."}],
                  "claim": {"section": "subjective", "text": "Patient denies fever.",
                            "citations": [{"utterance_id": "U2", "quote": "My ankle hurts."}]}})
    return cases


def write(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


class TransformersJudge:
    def __init__(self, snapshot, log_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Select exactly one approved physical GPU per process")
        if torch.cuda.get_device_capability(0)[0] < 7:
            raise RuntimeError("This FP16 protocol requires CUDA capability >= 7")
        set_seed(42)
        self.torch = torch
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, torch_dtype=torch.float16,
            device_map={"": 0}, attn_implementation="sdpa").eval()

    def complete_json(self, system, user):
        key = hashlib.sha256(json.dumps([system, user], ensure_ascii=False).encode()).hexdigest()
        cached = self.log_dir / (key + ".json")
        if cached.exists():
            call = json.loads(cached.read_text())
            if call["system"] != system or call["user"] != user:
                raise ValueError("Model call cache identity mismatch")
            return parse_json(call["raw_response"])
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda:0")
        if inputs.shape[-1] + 4096 > 16384:
            raise ValueError("Input exceeds frozen 16384-token budget; no truncation performed")
        with self.torch.inference_mode():
            output = self.model.generate(inputs, attention_mask=self.torch.ones_like(inputs),
                                         max_new_tokens=4096, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        raw = self.tokenizer.decode(output[0, inputs.shape[-1]:], skip_special_tokens=True)
        write(cached, {
            "system": system, "user": user, "raw_response": raw,
            "input_tokens": inputs.shape[-1], "generated_tokens": output.shape[-1] - inputs.shape[-1],
            "ended_with_eos": output[0, -1].item() == self.tokenizer.eos_token_id,
        })
        return parse_json(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--mode", choices=("challenge", "notes"), default="challenge")
    parser.add_argument("--note-linking", choices=("whole-note-v1", "fixed-spans-v2"), default="whole-note-v1")
    parser.add_argument("--input", type=Path, help="Private JSONL: id, original_note, utterances")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download(MODEL, revision=REVISION,
                                 local_files_only=not args.download_only,
                                 allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE*", "README*"])
    if args.download_only:
        print("PINNED FULL MODEL CACHED:", snapshot, flush=True)
        return
    if not args.output or args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("Provide --output and a valid --shard/--shards pair")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Explicitly set CUDA_VISIBLE_DEVICES to one approved GPU")
    if args.mode == "notes" and args.input is None:
        parser.error("notes mode requires --input")
    cases = challenge_cases() if args.mode == "challenge" else [
        json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Cases require unique IDs and a non-empty cohort")
    cohort_sha = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    destination = args.output / f"shard-{args.shard}"
    destination.mkdir(parents=True, exist_ok=True)
    lock = (destination / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = SPAN_PROTOCOL if args.mode == "notes" and args.note_linking == "fixed-spans-v2" else PROTOCOL
    config = {"protocol": protocol, "model_id": MODEL, "revision": REVISION,
              "note_linking": args.note_linking,
              "adapter": None, "mode": args.mode, "cohort_sha256": cohort_sha, "cohort_cases": len(cases),
              "module_sha256": hashlib.sha256((ROOT / "src/voice_to_soap/evidence_audit.py").read_bytes()).hexdigest(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "shard": args.shard, "shards": args.shards, "seed": 42,
              "precision": "float16", "max_new_tokens": 4096, "do_sample": False}
    import importlib.metadata
    config["packages"] = {p: importlib.metadata.version(p) for p in ("torch", "transformers", "accelerate")}
    config_path = destination / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Protocol changed; choose a fresh output directory")
    write(config_path, config)
    judge = None
    records = []
    for index, case in enumerate(cases):
        if index % args.shards != args.shard:
            continue
        path = destination / f"case-{index:04d}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["id"] != case["id"]:
                raise ValueError("Saved case identity mismatch")
        else:
            if judge is None:
                judge = TransformersJudge(snapshot, destination / "model-calls")
            try:
                if args.mode == "challenge":
                    audit = audit_claim(case["claim"], case["utterances"], judge)
                elif args.note_linking == "fixed-spans-v2":
                    audit = audit_note_spans(case["original_note"], case["utterances"], judge,
                        on_claim=lambda c: print("SPAN_AUDITED", case["id"], c["claim"]["claim_id"], c["verdict"], flush=True))
                else:
                    audit = audit_note(case["original_note"], case["utterances"], judge)
            except (ValueError, RuntimeError) as exc:
                audit = {"verdict": "unresolved", "error": str(exc), "review_required": True,
                         "clinician_approval_status": "pending"}
            record = {"id": case["id"], "input": case, "audit": audit}
            write(path, record)
        records.append(record)
        print("AUDITED", case["id"], record["audit"].get("verdict", "note"), flush=True)
    summary = {"protocol": protocol, "cases": len(records), "mode": args.mode,
               "clinical_factuality_measured": False, "clinician_approval_status": "pending"}
    if args.mode == "challenge":
        summary["confusion_counts"] = dict(Counter(
            f"{r['input']['expected']} -> {r['audit'].get('verdict', 'unresolved')}" for r in records))
        summary["correct"] = sum(r["input"]["expected"] == r["audit"].get("verdict") for r in records)
        summary["scope"] = "24 author-defined English controls; not clinical accuracy or an unseen benchmark"
    else:
        summary["text_coverage_passed"] = sum(r["audit"].get("text_coverage_check") == "passed" for r in records)
        summary["claim_verdicts"] = dict(Counter(c["verdict"] for r in records for c in r["audit"].get("claims", [])))
        summary["scope"] = "Exploratory audit of previously inspected generated notes; no clinician gold labels"
    write(destination / "summary.json", summary)
    print("AUDIT COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

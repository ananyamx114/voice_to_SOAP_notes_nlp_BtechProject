"""Full-FP16, two-GPU SOAP generation and source-linked audit for one audio demo."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from voice_to_soap.aci_soap import SYSTEM_PROMPT, SOAP_SECTIONS
from voice_to_soap.audio_demo import facts_with_source_ids, infer_demo_roles, select_evidence_in_pages, parse_demo_link_response
from voice_to_soap.evidence_audit import audit_note_spans
from voice_to_soap.io_utils import write_json
from voice_to_soap.llm import parse_json

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
ADAPTER_SHA = "b5208b88340a21477675373e32cce075b6f9f308634a31fb38471bcd54b38922"


class Backend:
    def __init__(self, adapter, output):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
        from peft import PeftModel
        if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
            raise RuntimeError("This full-FP16 demo expects the two authorized T4 cards")
        meta = json.loads((adapter / "adapter_metadata.json").read_text())
        if meta.get("base_model") != MODEL or meta.get("model_revision") != REVISION:
            raise ValueError("SOAP adapter base/revision mismatch")
        if hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest() != ADAPTER_SHA:
            raise ValueError("Selected transcript-conditioned adapter SHA mismatch")
        set_seed(42)
        snapshot = snapshot_download(MODEL, revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"])
        print("FULL_QWEN_CACHED", flush=True)
        self.torch, self.output = torch, output
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
            torch_dtype=torch.float16, device_map="balanced", max_memory={0: "13GiB", 1: "13GiB"},
            attn_implementation="sdpa")
        mapping = base.hf_device_map
        if any(str(v) in {"cpu", "disk"} for v in mapping.values()):
            raise RuntimeError("Unexpected CPU/disk offload; full GPU model was requested")
        self.model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).eval()
        self.device = self.model.get_input_embeddings().weight.device
        write_json(output / "model-provenance.json", {"model_id": MODEL, "revision": REVISION,
            "adapter_sha256": ADAPTER_SHA, "precision": "float16", "quantized": False,
            "device_map": mapping, "generation_adapter": "selected transcript-conditioned LoRA",
            "role_and_audit_adapter": "disabled; unadapted base", "seed": 42,
            "linker_source_fields": ["id", "role", "speaker_id", "text_raw"],
            "time_and_word_provenance": "retained in original utterance records; not repeated in linker prompt",
            "linker_paging": "all utterances in 24-record pages, union then select at most six",
            "note_max_new_tokens": 2048, "audit_max_new_tokens": 1024,
            "scope": "Single illustrative audio case, not the 200-example generation protocol"})
        from importlib.metadata import version
        write_json(output / "packages.json", {p: version(p) for p in ("torch", "transformers", "peft", "accelerate")})
        print("FULL_QWEN_READY", flush=True)

    def complete(self, system, user, adapted=False, budget=1024):
        identity = {"system": system, "user": user, "adapted": adapted, "max_new_tokens": budget}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        dest = self.output / "model-calls" / (key + ".json")
        if dest.exists():
            cached = json.loads(dest.read_text())
            if cached["request"] != identity:
                raise ValueError("Cached model call identity mismatch")
            return cached["raw_response"]
        tokens = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt").to(self.device)
        if tokens.shape[-1] + budget > 16384:
            raise ValueError("Input too long; refusing silent truncation")
        with self.torch.inference_mode(), (nullcontext() if adapted else self.model.disable_adapter()):
            result = self.model.generate(tokens, attention_mask=self.torch.ones_like(tokens),
                max_new_tokens=budget, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        raw = self.tokenizer.decode(result[0, tokens.shape[-1]:], skip_special_tokens=True)
        write_json(dest, {"request": identity, "raw_response": raw,
            "input_tokens": tokens.shape[-1], "generated_tokens": result.shape[-1]-tokens.shape[-1],
            "ended_with_eos": result[0, -1].item() == self.tokenizer.eos_token_id})
        return raw

    def complete_json(self, system, user):
        # Keep the complete source text but avoid repeating word-level metadata
        # (15k+ redundant tokens for this case) in every evidence-selection call.
        # audit_note_spans still preserves the original complete source records.
        if user.lstrip().startswith("{"):
            payload = json.loads(user)
            if "note_span" in payload and "utterances" in payload:
                payload["utterances"] = [
                    {k: u[k] for k in ("id", "role", "speaker_id", "text_raw") if k in u}
                    for u in payload["utterances"]]
                selected=select_evidence_in_pages(
                    lambda s,u:parse_demo_link_response(self.complete(s,u,budget=256)),system,payload)
                key=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
                write_json(self.output/'retrieval-pages'/(key+'.json'),selected)
                return selected
        return parse_json(self.complete(system, user))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utterances", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--resume-generated", type=Path, help="Verified prior stages for this exact ASR input; never a reference note")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    utterances = json.loads(args.utterances.read_text())
    identity = {"utterances_sha256": hashlib.sha256(args.utterances.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "audit_sha256": hashlib.sha256((ROOT/'src/voice_to_soap/evidence_audit.py').read_bytes()).hexdigest()}
    identity['audio_demo_sha256']=hashlib.sha256((ROOT/'src/voice_to_soap/audio_demo.py').read_bytes()).hexdigest()
    if args.resume_generated:
        identity['resumed_note_sha256']=hashlib.sha256((args.resume_generated/'soap-original.json').read_bytes()).hexdigest()
    config_path = args.outdir/'run-config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != identity:
        raise ValueError("Demo protocol/input changed; use a new output directory")
    write_json(config_path, identity)
    backend = Backend(args.adapter, args.outdir)
    if args.resume_generated:
        previous=args.resume_generated
        old_config=json.loads((previous/'run-config.json').read_text())
        if old_config['utterances_sha256']!=identity['utterances_sha256']:
            raise ValueError('Resumed note did not use the same ASR-derived input')
        model=json.loads((previous/'model-provenance.json').read_text())
        if model['adapter_sha256']!=ADAPTER_SHA or model['revision']!=REVISION:
            raise ValueError('Resumed note model mismatch')
        old_utterances=json.loads((previous/'utterances.json').read_text())
        if [{k:v for k,v in u.items() if k!='role'} for u in old_utterances]!=[{k:v for k,v in u.items() if k!='role'} for u in utterances]:
            raise ValueError('Source identities/text/timestamps changed in resumed stages')
        utterances=old_utterances
        roles=json.loads((previous/'role-assignments.json').read_text())
    else:
        utterances, roles = infer_demo_roles(backend, utterances)
    write_json(args.outdir/'role-assignments.json', roles)
    write_json(args.outdir/'utterances.json', utterances)
    print("ROLES_COMPLETE", len(roles), flush=True)
    facts = facts_with_source_ids(utterances)
    write_json(args.outdir/'candidate-facts.json', facts)
    dialogue = "\n".join(f"[{u['role']}] {u['text_raw']}" for u in utterances)
    if args.resume_generated:
        raw=json.loads((args.resume_generated/'soap-generation.json').read_text())['raw_response']
    else:
        raw = backend.complete(SYSTEM_PROMPT,
            "Write the SOAP note from this dialogue. Return all four fields as JSON string values."
            "\n\nDIALOGUE:\n" + dialogue, adapted=True, budget=2048)
    write_json(args.outdir/'soap-generation.json', {"raw_response": raw, "original_asr_dialogue": dialogue})
    note = parse_json(raw)
    if args.resume_generated and note!=json.loads((args.resume_generated/'soap-original.json').read_text()):
        raise ValueError('Resumed raw generation differs from preserved original note')
    if set(note) != set(SOAP_SECTIONS) or any(not isinstance(note[s], str) for s in SOAP_SECTIONS):
        raise ValueError("SOAP output must have exactly four string sections; raw failure preserved")
    write_json(args.outdir/'soap-original.json', note)
    print("SOAP_REUSED_UNCHANGED" if args.resume_generated else "SOAP_GENERATED", flush=True)
    audit = audit_note_spans(note, utterances, backend,
        on_claim=lambda c: print("DEMO_SPAN", c['claim']['claim_id'], c['verdict'], flush=True))
    write_json(args.outdir/'soap-audit.json', audit)
    unresolved=sum(c['verdict']=='unresolved' for c in audit['claims'])
    summary = {"status": "complete" if not unresolved else "audit_incomplete",
        "technical_audit_failures":unresolved,"generation_resumed_unchanged":bool(args.resume_generated),
        "source_utterances": len(utterances), "candidate_facts": len(facts),
        "spans": len(audit['claims']), "verdicts": dict(Counter(c['verdict'] for c in audit['claims'])),
        "numeric_flagged_spans": sum(bool(c['numeric_review_flags']) for c in audit['claims']),
        "automatic_checks_clear": audit['automated_checks_clear'], "review_required": True,
        "clinician_approval_status": "pending", "scope": "Illustrative ASR-input case, not clinical validation"}
    write_json(args.outdir/'completed.json', summary)
    print("DEMO_COMPLETE" if not unresolved else "DEMO_AUDIT_INCOMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

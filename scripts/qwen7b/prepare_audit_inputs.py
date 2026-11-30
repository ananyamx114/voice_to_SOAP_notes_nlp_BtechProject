"""Select saved valid outputs for an exploratory audit without regenerating notes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from voice_to_soap.clinical_facts import parse_dialogue_utterances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--per-stage", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_stage < 1:
        parser.error("--per-stage must be positive")
    selected = []
    for folder in args.records:
        count = 0
        for path in sorted(folder.glob("*.json")):
            record = json.loads(path.read_text())
            note = record.get("prediction_soap")
            if not isinstance(note, dict):
                continue
            selected.append({"id": f"{record['stage']}:{record['encounter_id']}",
                             "stage": record["stage"], "encounter_id": record["encounter_id"],
                             "source_record_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "original_note": note,
                             "utterances": parse_dialogue_utterances(record["dialogue"]),
                             "original_dialogue": record["dialogue"],
                             "citation_origin": "post-generation proposal, not generator-emitted citations"})
            count += 1
            if count == args.per_stage:
                break
        if count != args.per_stage:
            raise ValueError(f"Fewer than {args.per_stage} valid saved records in {folder}")
    if len({x["id"] for x in selected}) != len(selected):
        raise ValueError("Duplicate selected records")
    content = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in selected)
    if args.output.exists() and args.output.read_text() != content:
        raise ValueError("Existing input differs; select a fresh output filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content)
    print(json.dumps({"records": len(selected), "sha256": hashlib.sha256(content.encode()).hexdigest(),
                      "selection": "first valid saved records in filename order per stage",
                      "scope": "selected exploratory cases; not representative clinical performance"}))


if __name__ == "__main__":
    main()

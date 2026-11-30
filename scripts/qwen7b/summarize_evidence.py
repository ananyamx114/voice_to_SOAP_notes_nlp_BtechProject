"""Aggregate completed audit shards, retaining failures in denominators."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folders = sorted(args.input_root.glob("shard-*"))
    if not folders:
        raise ValueError("No shards found")
    configs = [json.loads((f / "run_config.json").read_text()) for f in folders]
    expected_shards = configs[0]["shards"]
    if len(configs) != expected_shards or {c["shard"] for c in configs} != set(range(expected_shards)):
        raise ValueError("Missing or duplicate shards")
    if len({json.dumps({k: v for k, v in c.items() if k != "shard"}, sort_keys=True) for c in configs}) != 1:
        raise ValueError("Shard protocols/cohorts differ")
    records = []
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text())  # only finished shards
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob("case-*.json"))]
        shard = json.loads((folder / "run_config.json").read_text())["shard"]
        expected_count = len(range(shard, configs[0]["cohort_cases"], expected_shards))
        if len(rows) != summary["cases"] or len(rows) != expected_count:
            raise ValueError("Shard count mismatch")
        records.extend(rows)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate case IDs")
    result = {"config": {k: v for k, v in configs[0].items() if k != "shard"},
              "cases": len(records), "clinical_factuality_measured": False,
              "review_required": True, "clinician_approval_status": "pending"}
    if configs[0]["mode"] == "challenge":
        result["confusion_counts"] = dict(Counter(
            f"{r['input']['expected']} -> {r['audit'].get('verdict', 'unresolved')}" for r in records))
        result["correct"] = sum(r["input"]["expected"] == r["audit"].get("verdict") for r in records)
        result["false_supports"] = sum(r["input"]["expected"] != "supported" and r["audit"].get("verdict") == "supported" for r in records)
        result["by_category"] = {}
        for category in sorted({r["input"]["category"] for r in records}):
            subset = [r for r in records if r["input"]["category"] == category]
            result["by_category"][category] = {
                "cases": len(subset),
                "confusion_counts": dict(Counter(
                    f"{r['input']['expected']} -> {r['audit'].get('verdict', 'unresolved')}" for r in subset))}
        result["scope"] = "Author-defined controls only; no clinical accuracy claim"
    else:
        result["text_coverage_passed"] = sum(r["audit"].get("text_coverage_check") == "passed" for r in records)
        result["unresolved_notes"] = sum("error" in r["audit"] for r in records)
        result["claim_verdicts"] = dict(Counter(c["verdict"] for r in records for c in r["audit"].get("claims", [])))
        result["numeric_flags"] = sum(bool(c["numeric_review_flags"]) for r in records for c in r["audit"].get("claims", []))
        result["scope"] = "Exploratory saved-note audit without clinician reference labels"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

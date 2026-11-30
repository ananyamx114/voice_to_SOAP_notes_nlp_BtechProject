"""Prepare one real audio encounter for a demo; never expose gold text to ASR."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_to_soap.audio import prepare_audio_file, load_audio, detect_speech
from voice_to_soap.datasets import load_manifest
from voice_to_soap.io_utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--encounter", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for r in load_manifest(args.manifest) if r["encounter_id"] == args.encounter]
    if len(rows) != 1 or rows[0]["language"] != "en":
        raise ValueError("Select one uniquely identified English encounter")
    row = rows[0]
    if not row["audio_path"]:
        raise ValueError("A real audio file is required")
    source = Path(row["audio_path"])
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selection = {"encounter_id": row["encounter_id"], "source_audio_sha256": source_sha,
                 "language": "en", "scope": "Previously inspected illustrative case, not independent test",
                 "gold_transcript_or_note_used_as_pipeline_input": False}
    selection_path = out / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Selection changed; use a fresh output folder")
    write_json(selection_path, selection)
    metadata = prepare_audio_file(source, out / "prepared.wav")
    write_json(out / "audio-preparation.json", metadata)
    audio, rate = load_audio(out / "prepared.wav", 16000)
    segments = detect_speech(audio, rate)
    write_json(out / "vad" / args.encounter / "speech_segments.json",
               {"source_duration_seconds": len(audio) / rate, "segments": segments,
                "model": "Silero VAD", "parameters": {"threshold": 0.5,
                "min_speech_duration_ms": 250, "min_silence_duration_ms": 100, "speech_pad_ms": 100}})
    with (out / "audio-only.csv").open("w", newline="") as stream:
        fields = ["encounter_id", "audio_path", "transcript", "reference_note", "language", "split"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"encounter_id": args.encounter, "audio_path": str(out / "prepared.wav"),
                         "transcript": "", "reference_note": "", "language": "en", "split": "demo"})
    print(json.dumps({**selection, "duration_seconds": len(audio) / rate,
                      "vad_intervals": len(segments), "outdir": str(out)}, indent=2))


if __name__ == "__main__":
    main()

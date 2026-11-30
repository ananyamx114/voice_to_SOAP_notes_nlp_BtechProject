"""Run the pinned full Community-1 acoustic model on prepared audio, locally."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")
    import soundfile as sf
    import torch
    from huggingface_hub import get_token
    from pyannote.audio import Pipeline
    torch.set_num_threads(4)
    revision = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
    model_id = "pyannote/speaker-diarization-community-1"
    token = get_token()
    if not token:
        raise RuntimeError("Use your existing HF login through HF_HOME; do not embed credentials")
    if args.output.exists():
        raise FileExistsError("Diarization output already exists; preserve it")
    waveform, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    if rate != 16000 or waveform.shape[1] != 1:
        raise ValueError("Use the prepared mono 16 kHz waveform")
    started = time.monotonic()
    pipeline = Pipeline.from_pretrained(model_id, revision=revision, token=token)
    # Passing a waveform avoids an unnecessary codec dependency for prepared PCM.
    result = pipeline({"waveform": torch.from_numpy(waveform.T.copy()), "sample_rate": rate}, num_speakers=2)
    annotation = result.exclusive_speaker_diarization
    names, segments = {}, []
    for segment, _, label in annotation.itertracks(yield_label=True):
        name = names.setdefault(str(label), f"speaker_{len(names)}")
        segments.append({"start": float(segment.start), "end": float(segment.end), "speaker_id": name})
    if not segments:
        raise RuntimeError("No acoustic speaker segments produced")
    data = {"model_id": model_id, "revision": revision, "device": "cpu", "num_speakers_assumed": 2,
            "audio_sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest(),
            "seconds": time.monotonic()-started, "segments": segments,
            "scope": "Real exclusive diarization; no gold speaker roles used; DER not measured"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.partial')
    temp.write_text(json.dumps(data, indent=2)+'\n');temp.replace(args.output)
    print(json.dumps({"status": "complete", "segments": len(segments), "speakers": len(names), "seconds": data["seconds"]}), flush=True)


if __name__ == "__main__":
    main()

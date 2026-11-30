"""Keep source word identities and audio times through an illustrative SOAP run."""
import math
from .audio import assign_speakers
from .clinical_facts import extract_clinical_facts


def group_words(words, diarization_segments):
    tagged = assign_speakers(words, diarization_segments)
    utterances, current = [], []
    abbreviations = {"mr.", "mrs.", "ms.", "dr.", "e.g.", "i.e."}

    def flush():
        if not current:
            return
        utterances.append({"id": f"U{len(utterances)+1}",
            "start": min(w["start"] for w in current), "end": max(w["end"] for w in current),
            "speaker_id": current[0]["speaker_id"], "role": "unknown",
            "text_raw": " ".join(w["text_raw"].strip() for w in current),
            "text_normalized": " ".join(w["text_raw"].strip() for w in current),
            "asr_word_ids": [w["id"] for w in current]})
        current.clear()

    ids = set()
    for word in tagged:
        if word["id"] in ids or not word.get("text_raw", "").strip():
            raise ValueError("ASR words need unique IDs and non-empty text")
        ids.add(word["id"])
        start, end = word.get("start"), word.get("end")
        if (start is None or end is None or not math.isfinite(start) or not math.isfinite(end)
                or end < start):
            raise ValueError("Cannot invent missing or invalid ASR word timestamps")
        if current:
            previous = current[-1]
            sentence_end = (previous["text_raw"].rstrip().endswith((".", "?", "!"))
                            and previous["text_raw"].strip().casefold() not in abbreviations)
            if (word["speaker_id"] != previous["speaker_id"] or sentence_end
                    or start - previous["end"] > 1.0 or end - current[0]["start"] > 30):
                flush()
        current.append(word)
    flush()
    if sum(len(u["asr_word_ids"]) for u in utterances) != len(words):
        raise ValueError("Word coverage changed during grouping")
    return utterances


def facts_with_source_ids(utterances):
    dialogue = "\n".join(f"[{u['role']}] {u['text_raw']}" for u in utterances)
    if any("\n" in u["text_raw"] for u in utterances):
        raise ValueError("Expected single-line grouped utterances")
    lookup = {f"U{i}": u for i, u in enumerate(utterances, 1)}
    facts = extract_clinical_facts(dialogue)
    for fact in facts:
        source = lookup[fact["evidence"]]
        fact["evidence"] = source["id"]
        fact["audio_start"] = source["start"]
        fact["audio_end"] = source["end"]
        fact["asr_word_ids"] = source["asr_word_ids"]
    return facts

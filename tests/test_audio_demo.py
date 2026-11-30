import unittest
from voice_to_soap.audio_demo import group_words, facts_with_source_ids


class AudioDemoTests(unittest.TestCase):
    def test_word_coverage_speakers_and_timestamps(self):
        words = [{"id": f"W{i}", "text_raw": text, "start": i, "end": i+.8}
                 for i, text in enumerate(["No", "fever.", "Take", "5", "mg."], 1)]
        segments = [{"start": 0, "end": 3, "speaker_id": "speaker_0"},
                    {"start": 3, "end": 7, "speaker_id": "speaker_1"}]
        utterances = group_words(words, segments)
        self.assertEqual([u["text_raw"] for u in utterances], ["No fever.", "Take 5 mg."])
        self.assertEqual([w for u in utterances for w in u["asr_word_ids"]], [w["id"] for w in words])
        self.assertEqual(utterances[1]["speaker_id"], "speaker_1")
        self.assertEqual(utterances[0]["start"], 1)
        self.assertEqual(utterances[0]["end"], 2.8)
        utterances[0]["id"] = "SOURCE_A"
        utterances[0]["role"] = "patient"
        facts = facts_with_source_ids(utterances)
        self.assertEqual(facts[0]["evidence"], "SOURCE_A")
        self.assertEqual(facts[0]["asr_word_ids"], ["W1", "W2"])

    def test_missing_word_time_is_not_invented(self):
        with self.assertRaises(ValueError):
            group_words([{"id": "W1", "start": None, "end": 2, "text_raw": "fever"}], [])

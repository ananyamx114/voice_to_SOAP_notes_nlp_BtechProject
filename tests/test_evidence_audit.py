import unittest
from unittest.mock import Mock

from voice_to_soap.evidence_audit import (audit_claim, audit_note, audit_note_spans,
                                        fixed_note_spans, source_index, validate_note_claims)


class EvidenceAuditTests(unittest.TestCase):
    def setUp(self):
        self.sources = [{"id": "U1", "role": "doctor", "text_raw": "Take 5 mg daily. No fever."}]
        self.claim = {"section": "plan", "text": "Take 5 mg daily.",
                      "citations": [{"utterance_id": "U1", "quote": "Take 5 mg daily."}]}
        self.llm = Mock()
        self.llm.complete_json.return_value = {"verdict": "supported", "reason": "Explicit plan"}

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            source_index(self.sources * 2)

    def test_bad_citations_cannot_pass_semantic_model(self):
        for citations in ([], [{"utterance_id": "U99", "quote": "Take 5 mg daily."}],
                          [{"utterance_id": "U1", "quote": "Take 50 mg daily."}]):
            with self.subTest(citations=citations):
                result = audit_claim({**self.claim, "citations": citations}, self.sources, self.llm)
                self.assertEqual(result["verdict"], "invalid_evidence")
                self.assertTrue(result["review_required"])
        self.llm.complete_json.assert_not_called()

    def test_exact_quote_is_not_automatically_supported(self):
        self.llm.complete_json.return_value = {"verdict": "contradicted", "reason": "Dose changed"}
        result = audit_claim({**self.claim, "text": "Take 50 mg daily."}, self.sources, self.llm)
        self.assertEqual(result["verdict"], "contradicted")
        self.assertEqual(result["numeric_review_flags"], ["50"])

    def test_supported_still_requires_clinician(self):
        result = audit_claim(self.claim, self.sources, self.llm)
        self.assertTrue(result["automated_checks_clear"])
        self.assertEqual(result["clinician_approval_status"], "pending")
        self.assertTrue(result["review_required"])
        prompt = self.llm.complete_json.call_args.args[1]
        self.assertIn("No fever", prompt)  # full context, not just a convenient quote
        self.assertIn("doctor", prompt)

    def test_invalid_semantic_response_fails_closed(self):
        for payload in ({"verdict": "supported"}, {"verdict": []}, {"verdict": "approved", "reason": "ok"}):
            self.llm.complete_json.return_value = payload
            self.assertEqual(audit_claim(self.claim, self.sources, self.llm)["verdict"], "unresolved")

    def test_note_audit_preserves_text_and_resolves_source_offsets(self):
        note = dict(subjective="", objective="", assessment="", plan="Take 5 mg daily.")
        self.llm.complete_json.side_effect = [
            {"claims": [self.claim]}, {"verdict": "supported", "reason": "Explicit plan"}]
        result = audit_note(note, self.sources, self.llm)
        self.assertEqual(result["original_note"], note)
        self.assertEqual(result["claims"][0]["resolved_evidence"][0]["start"], 0)
        self.assertEqual(result["claims"][0]["resolved_evidence"][0]["end"], 16)
        self.assertTrue(result["review_required"])

    def test_note_with_dropped_content_is_not_a_success(self):
        self.llm.complete_json.return_value = {"claims": []}
        with self.assertRaises(ValueError):
            audit_note(dict(subjective="No fever.", objective="", assessment="", plan=""), self.sources, self.llm)

    def test_note_coverage_rejects_rewrites_and_omissions(self):
        note = dict(subjective="No fever. Headache persists.", objective="", assessment="", plan="")
        correct = {"claims": [{"section": "subjective", "text": "No fever."},
                              {"section": "subjective", "text": "Headache persists."}]}
        self.assertEqual(len(validate_note_claims(note, correct)), 2)
        for claims in (correct["claims"][:1], list(reversed(correct["claims"])),
                       [{"section": "subjective", "text": "Fever denied."}]):
            with self.assertRaises(ValueError):
                validate_note_claims(note, {"claims": claims})

    def test_fixed_spans_preserve_decimals_punctuation_and_offsets(self):
        note = dict(subjective='  No fever. Headache persists!\n- "Quoted" symptom.  ',
                    objective="", assessment="", plan="Take 0.5 mg daily.\nReview later.")
        spans = fixed_note_spans(note)
        self.assertEqual(len(spans), 5)
        self.assertEqual(spans[3]["text"], "Take 0.5 mg daily.")
        for span in spans:
            self.assertEqual(note[span["section"]][span["note_start"]:span["note_end"]], span["text"])
        self.assertEqual(len(validate_note_claims(note, {"claims": spans})), 5)

    def test_bad_link_does_not_discard_other_note_spans(self):
        note = dict(subjective="", objective="", assessment="", plan="Take 5 mg daily. No fever.")
        self.llm.complete_json.side_effect = [ValueError("Malformed link response"),
            {"utterance_ids": ["U1"]}, {"verdict": "supported", "reason": "Source agrees"}]
        progress = []
        result = audit_note_spans(note, self.sources, self.llm, on_claim=progress.append)
        self.assertEqual([c["verdict"] for c in result["claims"]], ["unresolved", "supported"])
        self.assertEqual(len(progress), 2)
        self.assertEqual(result["original_note"], note)
        self.assertTrue(result["review_required"])
        self.assertFalse(result["automated_checks_clear"])
        self.assertEqual(result["claims"][1]["resolved_evidence"][0]["quote"], self.sources[0]["text_raw"])

    def test_unknown_selected_id_is_not_dropped(self):
        note = dict(subjective="No fever.", objective="", assessment="", plan="")
        self.llm.complete_json.return_value = {"utterance_ids": ["U99"]}
        result = audit_note_spans(note, self.sources, self.llm)
        self.assertEqual(result["claims"][0]["verdict"], "invalid_evidence")
        self.assertIn("unknown_utterance_id", result["claims"][0]["structural_issues"])
        self.llm.complete_json.assert_called_once()

    def test_empty_selected_ids_remain_visible(self):
        note = dict(subjective="No fever.", objective="", assessment="", plan="")
        self.llm.complete_json.return_value = {"utterance_ids": []}
        result = audit_note_spans(note, self.sources, self.llm)
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(result["claims"][0]["verdict"], "invalid_evidence")


if __name__ == "__main__":
    unittest.main()

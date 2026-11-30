import unittest
from unittest.mock import Mock
from voice_to_soap.audio_demo import group_words, facts_with_source_ids, infer_demo_roles, select_evidence_in_pages, parse_demo_link_response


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

    def test_bad_role_evidence_keeps_unknown_and_preserves_audio_links(self):
        source=[{'id':'U1','speaker_id':'speaker_0','role':'unknown','text_raw':'No fever.',
                 'start':1,'end':2,'asr_word_ids':['W1','W2']}]
        llm=Mock();llm.complete_json.return_value={'role':'patient','evidence':['U999'],'reason':'Answer'}
        updated,assignments=infer_demo_roles(llm,source)
        self.assertEqual(updated[0]['role'],'unknown')
        self.assertEqual(updated[0]['asr_word_ids'],['W1','W2'])
        self.assertEqual(assignments[0]['status'],'unresolved')

    def test_role_assignment_accepts_only_source_backed_interpretation(self):
        source=[{'id':'U1','speaker_id':'speaker_0','role':'unknown','text_raw':'No fever.'}]
        llm=Mock();llm.complete_json.return_value={'role':'patient','evidence':['U1'],'reason':'Symptom answer',
                                                'speaker_id':'invented_other_speaker'}
        updated,assignments=infer_demo_roles(llm,source)
        self.assertEqual(updated[0]['role'],'patient')
        self.assertEqual(assignments[0]['evidence'],['U1'])
        self.assertEqual(assignments[0]['speaker_id'],'speaker_0')

    def test_evidence_pages_visit_every_source_without_truncation(self):
        sources=[{'id':f'U{i}','text_raw':f'Utterance {i}.'} for i in range(55)]
        visited=[]
        def call(system,user):
            import json
            page=json.loads(user)['utterances'];visited.extend(u['id'] for u in page)
            return {'utterance_ids':[page[0]['id']]}
        result=select_evidence_in_pages(call,'select',{'utterances':sources,'note_span':{'text':'test'}},page_size=24)
        self.assertEqual(visited,[u['id'] for u in sources])
        self.assertEqual(result['utterance_ids'],['U0','U24','U48'])

    def test_paged_selection_rejects_off_page_source(self):
        with self.assertRaises(ValueError):
            select_evidence_in_pages(lambda s,u:{'utterance_ids':['U99']},'select',
                {'utterances':[{'id':'U1','text_raw':'Text'}],'note_span':{'text':'test'}})

    def test_only_empty_selection_array_is_normalized(self):
        self.assertEqual(parse_demo_link_response('[]')['utterance_ids'],[])
        with self.assertRaises(ValueError):parse_demo_link_response('["U999"]')

    def test_selector_retries_invalid_count_once_without_altering_source(self):
        import json
        source=[{'id':f'U{i}','text_raw':f'Text {i}'} for i in range(8)]
        calls=[]
        def call(system,user):
            calls.append(json.loads(user))
            return {'utterance_ids':[s['id'] for s in source[:7 if len(calls)==1 else 6]]}
        result=select_evidence_in_pages(call,'select',{'utterances':source,'note_span':{'text':'fixed'}})
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[0],calls[1])
        self.assertEqual(len(result['utterance_ids']),6)
        self.assertEqual(len(result['format_retries']),1)

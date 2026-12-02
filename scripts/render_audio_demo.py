"""Render an executed audio-to-SOAP demo as private Markdown, CSV and HTML."""
import argparse
import base64
from collections import Counter
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--cloud-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    local, cloud, out = args.local_root, args.cloud_root, args.outdir
    completed = json.loads((cloud/'completed.json').read_text())
    if completed['status'] != 'complete':
        raise ValueError('Do not render an incomplete run as a completed demonstration')
    audit = json.loads((cloud/'soap-audit.json').read_text())
    note = json.loads((cloud/'soap-original.json').read_text())
    if audit['original_note'] != note or audit['clinician_approval_status'] != 'pending':
        raise ValueError('Note identity/approval state mismatch')
    if any(c['verdict']=='unresolved' for c in audit['claims']):
        raise ValueError('The audit still has unresolved technical failures; do not present it as a completed demo')
    if len(audit['claims'])!=completed['spans']:
        raise ValueError('Audit/summary span counts differ')
    utterances = audit['utterances']
    selection=json.loads((local/'selection.json').read_text())
    words = {w['id']: w for w in json.loads((local/'asr-words.json').read_text())}
    for u in utterances:
        if not u['asr_word_ids'] or any(wid not in words for wid in u['asr_word_ids']):
            raise ValueError('Missing ASR word provenance')
        original=[words[wid] for wid in u['asr_word_ids']]
        if (' '.join(w['text_raw'].strip() for w in original)!=u['text_raw']
                or min(w['start'] for w in original)!=u['start'] or max(w['end'] for w in original)!=u['end']):
            raise ValueError('Utterance text/audio times differ from the original ASR word chain')
    if Counter(w for u in utterances for w in u['asr_word_ids'])!=Counter(words.keys()):
        raise ValueError('ASR words were duplicated or dropped')
    sources = {u['id']: u for u in utterances}
    out.mkdir(parents=True, exist_ok=True)
    lines = ['# Audio-to-SOAP demonstration', '',
             '**Automatically audited; clinician approval pending.**', '',
             'One previously inspected synthetic English BeTraC consultation. '
             'This is an illustrative integration example, not clinical validation.', '',
             'Audio source: [BeTraC 2026 Synth-DoPaCo](https://huggingface.co/datasets/BeTraC/betrac-2026), '
             f"{selection['encounter_id']}, CC BY 4.0. Audio was converted to mono 16 kHz; "
             'the transcript and SOAP note shown here are model outputs, not the dataset reference note.', '',
             '## Original generated SOAP note', '']
    for section, text in note.items():
        lines += [f'### {section.title()}', '', text, '']
    lines += ['## Evidence audit', '']
    with (out/'evidence-links.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['claim_id','section','note_text','model_verdict','reason','numeric_flags',
                         'utterance_id','speaker_role','audio_start','audio_end','asr_word_ids','source_text'])
        for c in audit['claims']:
            claim = c['claim']
            lines += [f"### {claim['claim_id']} — {claim['section']} — model {c['verdict']}",
                      '', claim['text'], '', 'Reason: '+c['reason'], '']
            citations = c.get('resolved_evidence') or []
            if not citations:
                lines += ['No resolved source evidence.', '']
            for evidence in citations:
                u = sources[evidence['utterance_id']]
                lines += [f"{u['id']} [{u['role']}, {u['start']:.2f}–{u['end']:.2f} s]: {u['text_raw']}", '']
                writer.writerow([claim['claim_id'],claim['section'],claim['text'],c['verdict'],c['reason'],
                    ';'.join(c['numeric_review_flags']),u['id'],u['role'],u['start'],u['end'],
                    ';'.join(u['asr_word_ids']),u['text_raw']])
            if not citations:
                writer.writerow([claim['claim_id'],claim['section'],claim['text'],c['verdict'],c['reason'],
                                 ';'.join(c['numeric_review_flags']),'','','','','',''])
    lines += ['## Limitations', '',
        'Source selection and support judgments are model outputs and can be wrong. '
        'Unknown speakers remain unknown. Numeric alerts do not establish dose errors. '
        'Evidence is relative to ASR text; recognition errors can propagate. '
        'No clinician adjudication has been performed. The note is not automatically revised.', '']
    (out/'DEMO_REPORT.md').write_text('\n'.join(lines))
    summary = {**completed, 'encounter_id':selection['encounter_id'],
               'asr_words':len(words),'utterance_speaker_counts':dict(Counter(u['speaker_id'] for u in utterances)),
               'utterance_role_counts':dict(Counter(u['role'] for u in utterances)),
               'source_word_links_checked':True,'clinician_approval_status':'pending'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    payload = json.dumps({'note':note,'audit':audit,'summary':summary},ensure_ascii=False).replace('<','\\u003c').replace('&','\\u0026')
    audio = base64.b64encode((local/'prepared.wav').read_bytes()).decode()
    page = '''<!doctype html><meta charset="utf-8"><title>Audio-to-SOAP evidence demo</title>
<style>body{font:16px system-ui;margin:24px;background:#f5f7fa;color:#16202a}header,article{background:white;padding:18px;border-radius:10px;margin-bottom:14px}h1{font-size:25px}.columns{display:grid;grid-template-columns:1fr 1fr;gap:18px}.pending{background:#fff0cb;padding:12px}.claim{border-left:4px solid #768ba3;padding:12px;margin:12px 0;white-space:pre-wrap}.flag{border-color:#b65e16}.selected{background:#fff0cb}.source{padding:10px;border-bottom:1px solid #ddd;white-space:pre-wrap}button{margin:4px;padding:6px;cursor:pointer}pre{white-space:pre-wrap;font:inherit}audio{width:100%}@media(max-width:800px){.columns{display:block}}</style>
<header><h1>Audio → SOAP → source evidence</h1><p class="pending">Automatically audited. Clinician approval pending. Model verdicts are not clinical validation.</p>
<p>Previously inspected synthetic English consultation. Select a source ID to inspect its ASR text and play the corresponding audio.</p>
<p>Audio: <a href="https://huggingface.co/datasets/BeTraC/betrac-2026">BeTraC 2026 Synth-DoPaCo</a>, CC BY 4.0; converted to mono 16 kHz. Transcript and note are model-generated outputs.</p>
<audio id="audio" controls src="data:audio/wav;base64,AUDIO"></audio><p id="stats"></p></header>
<div class="columns"><div><article><h2>Original generated SOAP note</h2><div id="note"></div></article><article><h2>Model review decisions</h2><div id="claims"></div></article></div>
<article><h2>Source utterances</h2><p>IDs, roles, source times and ASR word links are retained. Roles are model interpretations.</p><div id="sources"></div></article></div>
<script id="data" type="application/json">PAYLOAD</script><script>
const data=JSON.parse(document.getElementById('data').textContent),audio=document.getElementById('audio');
function el(tag,text,parent){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(parent)parent.appendChild(n);return n;}
document.getElementById('stats').textContent=data.summary.spans+' note spans • '+data.summary.source_utterances+' source utterances • '+data.summary.asr_words+' ASR word links';
for(const [s,text]of Object.entries(data.note)){el('h3',s,document.getElementById('note'));el('pre',text,document.getElementById('note'));}
for(const u of data.audit.utterances){const n=el('div',undefined,document.getElementById('sources'));n.className='source';n.id='source-'+u.id;
el('strong',u.id+' • '+u.role+' • '+u.start.toFixed(2)+'–'+u.end.toFixed(2)+' seconds',n);el('p',u.text_raw,n);el('small','ASR words: '+u.asr_word_ids.join(', '),n);}
for(const c of data.audit.claims){const n=el('div',undefined,document.getElementById('claims'));n.className='claim'+(c.automated_checks_clear?'':' flag');
el('strong',c.claim.claim_id+' • '+c.claim.section+' • model '+c.verdict,n);el('p',c.claim.text,n);el('p',c.reason,n);
if(c.numeric_review_flags.length)el('p','Numeric review: '+c.numeric_review_flags.join(', '),n);
for(const e of c.resolved_evidence||[]){const b=el('button',e.utterance_id,n);b.onclick=()=>{const u=data.audit.utterances.find(x=>x.id===e.utterance_id);document.querySelectorAll('.selected').forEach(x=>x.classList.remove('selected'));const s=document.getElementById('source-'+u.id);s.classList.add('selected');s.scrollIntoView({block:'center',behavior:'smooth'});audio.currentTime=Math.max(0,u.start-.2);audio.play().catch(()=>{});};}}
</script>'''
    (out/'demo.html').write_text(page.replace('AUDIO',audio).replace('PAYLOAD',payload))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

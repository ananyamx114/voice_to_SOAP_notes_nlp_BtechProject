"""Build canonical source utterances from actual ASR words and acoustic speakers."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from voice_to_soap.audio_demo import group_words


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asr',type=Path,required=True)
    parser.add_argument('--diarization',type=Path,required=True)
    parser.add_argument('--outdir',type=Path,required=True)
    args=parser.parse_args()
    record=json.loads(args.asr.read_text())
    if record['status']!='complete':raise ValueError('ASR must have completed successfully')
    words=[{'id':f'W{i}','text_raw':c['text'],'start':c['start'],'end':c['end'],
            'confidence':c.get('confidence'),'role':'unknown'} for i,c in enumerate(record['chunks'],1)]
    diarization=json.loads(args.diarization.read_text())
    utterances=group_words(words,diarization['segments'])
    args.outdir.mkdir(parents=True,exist_ok=True)
    for filename,value in [('asr-words.json',words),('utterances.pre-role.json',utterances)]:
        path=args.outdir/filename
        content=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
        if path.exists() and path.read_text()!=content:raise ValueError('Existing provenance differs; choose a fresh directory')
        path.write_text(content)
    print(json.dumps({'asr_words':len(words),'utterances':len(utterances),'gold_text_used':False}))


if __name__=='__main__':main()

"""Generate from prompts alone. Score the final line independently of loss."""
from pathlib import Path
import re,json,torch
from decimal import Decimal
from .data import format_row,group
from .model import load,generate,encode,next_logits,batch
from v146.evaluate import tests

def final_number(text):
    match = re.search(r'(?m)^####[ \t]*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\Z',text)
    return Decimal(match[1].replace(',','')) if match else None

@torch.inference_mode()
def check(path,records,n=4,limit=256,device='cpu'):
    m,t=load(path,device)
    # A reversible renaming leaves the reader state unchanged.
    qs = ['K before M. M before R. Is K before R?', 'X before Y. Y before Z. Is X before Z?']
    h = m.reader(*batch(qs,m.vocab,device))
    rows = [encode(m,t,q) for q in qs]
    assert all(r.evidence for r in rows)
    logits = next_logits(m,rows)
    result = dict(state_difference=float((h[0]-h[1]).abs().max()),
                  raw_logit_difference=float((logits[0]-logits[1]).abs().max()))
    rel = {}
    for name,items in tests(2).items():
        outputs = [generate(m,t,q,4) for q,_ in items]
        rel[name] = dict(n=len(items), reader=sum(r['reader'] for r in outputs),
                         exact=sum(r['text'].strip()==a and r['stop']=='eos'
                                   for r,(_,a) in zip(outputs,items)))
    result['relations'] = rel
    details = []
    for r in records:
        q,a = format_row('gsm',r)
        mark = group(r,q,a)
        if int(mark[:8],16)%10!=0: continue
        answer = generate(m,t,q,limit)
        guess,truth = final_number(answer['text']),final_number(a)
        assert truth is not None
        details.append(dict(question_hash=mark,stop=answer['stop'],parsed=guess is not None,
                            correct=guess==truth and answer['stop']=='eos'))
        if len(details)>=n:break
    result['math'] = dict(n=len(details),correct=sum(x['correct'] for x in details),
                          limit=limit,rows=details)
    return result

if __name__=='__main__':
    import sys,gzip
    torch.set_num_threads(2)
    results=check(sys.argv[1],json.load(gzip.open(sys.argv[2])))
    Path(sys.argv[3]).write_text(json.dumps(results,indent=2))
    print(results,flush=True)

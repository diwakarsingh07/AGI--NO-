"""Small full-weight experiment. One family per batch, with a separate retention check."""
import json, random, math
from pathlib import Path
import torch
from .data import MIX, LM, fetch, format_row, group, key
from .model import load, encode, loss, next_logits, windows, save
from v146.data import training

def prepare(model,tok,read,counts,size=1024,mix=MIX):
    if not 1<=size<=model.net.config['context']: raise ValueError('Invalid size')
    train, val, info, seen = {}, {}, {}, set()
    for k in mix:
        tr, va = [], []
        rejected = duplicates = 0
        if k=='relation':
            for dest,seed,count in ((tr,147,512),(va,148,32)):
                dest.extend(encode(model,tok,r.text,r.answer) for r in training(seed,count))
            if max(map(len,tr+va))>size: raise ValueError('Increase size for relation')
        else:
            for r in read(k, counts[k]):
                pair = format_row(k,r)
                if not pair or not pair[1].strip():
                    rejected += 1
                    continue
                q,a = pair
                mark = key(q or a)
                if mark in seen:
                    duplicates += 1
                    continue
                seen.add(mark)
                dest = va if int(group(r,q,a)[:8],16)%10==0 else tr
                if k in LM:
                    dest.extend(windows(tok,a,size))
                else:
                    row = encode(model,tok,q,a)
                    if len(row)>size:
                        rejected += 1
                        continue
                    dest.append(row)
        if not tr or not va:
            raise ValueError(f'{k} needs a larger sample for grouped splits')
        train[k],val[k] = tr,va
        info[k] = dict(train=len(tr),validation=len(va),rejected=rejected,duplicates=duplicates)
        print(k,info[k],flush=True)
    return train,val,info

@torch.no_grad()
def evaluate(m,t,val,n):
    m.eval()
    out = {}
    for k,rows in val.items():
        chosen = rows[:n]
        acc = sum(float(loss(m,[r])) for r in chosen)
        out[k] = acc/len(chosen)
    rel = val.get('relation',[])[:2*n]
    correct = 0
    for i in range(0,len(rel),4):
        chunk = rel[i:i+4]
        preds = next_logits(m,[encode(m,t,r.evidence) for r in chunk]).argmax(-1).tolist()
        correct += sum(p==r.target[0] for p,r in zip(preds,chunk))
    return dict(nll=out,mean=sum(out.values())/len(out),relation_first=correct,relation_n=len(rel))

def run(initial,folder,read,counts,steps=500,batch_size=2,interval=50,nval=8,
        device='cpu',lr=2e-5,seed=147,mix=MIX):
    if min(steps,batch_size,interval,nval)<1: raise ValueError('Use positive settings')
    out = Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError('Use a fresh output folder')
    rng = random.Random(seed)
    torch.manual_seed(seed)
    m,t = load(initial,device)
    tr,val,info = prepare(m,t,read,counts,mix=mix)
    opt = torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
    ref = evaluate(m,t,val,nval)
    report = dict(seed=seed,steps=steps,batch=batch_size,lr=lr,mix=mix,counts=counts,
                  parameters=sum(p.numel() for p in m.parameters()),data=info,
                  before=ref,nval=nval,history=[],best_step=0,targets={k:0 for k in mix})
    print('Initial',ref,flush=True)
    best = ref['mean']
    for step in range(1,steps+1):
        m.train()
        opt.zero_grad(set_to_none=True)
        k = rng.choices(list(mix),weights=list(mix.values()))[0]
        rows = rng.choices(tr[k],k=batch_size)
        report['targets'][k] += sum(len(r.target) for r in rows)
        value = loss(m,rows)
        value.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%10==0:
            print(step,k,round(float(value.detach()),4),flush=True)
        if step%interval==0 or step==steps:
            score = evaluate(m,t,val,nval)
            report['history'].append(dict(step=step,**score))
            if score['relation_first']>=ref['relation_first'] and score['mean']<best:
                save(out/'best.pt',m,t,step)
                best = score['mean']
                report['best_step'] = step
            print(step,score,'selected',report['best_step'],flush=True)
            (out/'metrics.json').write_text(json.dumps(report,indent=2))
    save(out/'last.pt',m,t,steps)
    return report

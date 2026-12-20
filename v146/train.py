"""Phase 1 teaches clause roles and recurrent updates. Phase 2 trains all weights."""
import argparse
from collections import Counter
from pathlib import Path
import json
import random
import torch
import torch.nn.functional as F

from neural.dynamic import load
from neural.dynamic_train import atomic
from .model import batch,ReasonDecoder,segment
from .data import training,generate


def vocabulary(examples):
    counts=Counter(w for row in examples for w in {term for sentence in segment(row.text) for term in sentence})
    return {w:i+2 for i,w in enumerate(sorted(w for w,k in counts.items() if k>=8))}


def supervision(rows,args,steps):
    lex,ids=args
    roles=torch.zeros((*lex.shape,4))
    targets=torch.zeros((steps+1,*lex.shape,2))
    for i,row in enumerate(rows):
        tokens=segment(row.text)
        for j,(_,a,b) in enumerate(row.clauses):
            start=2 if j==len(tokens)-1 else 0
            roles[i,j,tokens[j].index(a.casefold()),start]=1
            roles[i,j,tokens[j].index(b.casefold()),start+1]=1
        for d,initial in enumerate(row.query):
            seen={initial}
            for step in range(steps+1):
                reached={w.casefold() for w in seen}
                for j,sentence in enumerate(tokens):
                    for k,w in enumerate(sentence):
                        if w in reached:targets[step,i,j,k,d]=1
                seen=seen|{b for _,a,b in row.clauses[:-1] if a in seen}
    return roles.to(lex.device),targets.to(lex.device)


def validation():
    return sum((generate(600+k,2,f"Valid{k}",depth,style,case,True)
                for k,(depth,style,case) in enumerate([
        (2,"order","connected"),(4,"race","connected"),(3,"time","unknown"),
        (4,"order","conflict"),(4,"paraphrase","connected"),(2,"race","unknown"),
        (4,"height","connected"),(3,"value","conflict"),(3,"mass","unknown"),
        (4,"dependency","connected")])),[])


def metric(model,tok,rows):
    preds=model.generate([r.text for r in rows],tok,limit=3)
    hits=[y==r.answer for y,r in zip(preds,rows)]
    return dict(correct=sum(hits),both=sum(a and b for a,b in zip(hits[::2],hits[1::2])),
                total=len(hits),outputs=dict(Counter(preds)))


def train(initial,out,presteps=340,steps=120,device="cpu",seed=146):
    if min(presteps,steps)<1:raise ValueError("Both stages must run")
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    if (out/"model.pt").exists():raise FileExistsError("Use a new experiment folder")
    torch.manual_seed(seed)
    rng=random.Random(seed)
    base,tok=load(initial)
    rows=training(seed,1024)
    vocab=vocabulary(rows)
    model=ReasonDecoder(base,vocab).to(device)
    print("Reader lexicon",vocab,flush=True)
    labels={r.answer:tok.encode(r.answer) for r in rows}
    if any(len(v)!=1 for v in labels.values()):
        raise ValueError("Use the V145 pilot vocabulary or a compatible word checkpoint")
    warm=torch.optim.Adam(model.reader.parameters(),lr=.015)
    samples=[]
    for i in range(0,512,16):
        subset=rows[i:i+16]
        args=batch([r.text for r in subset],vocab,device)
        roles,target=supervision(subset,args,4)
        samples.append((args,roles,target))
    for i in range(presteps):
        args,roles,target=samples[i%len(samples)]
        h,logits,states=model.reader(*args,rounds=4,trace=True)
        role_loss=F.binary_cross_entropy_with_logits(logits,roles,pos_weight=roles.new_tensor(7.))
        state_loss=F.binary_cross_entropy(torch.stack(states),target)
        loss=role_loss+2*state_loss
        warm.zero_grad(set_to_none=True)
        loss.backward()
        warm.step()
        if i==0 or (i+1)%50==0 or i+1==presteps:
            print("Reader",i+1,round(loss.item(),6),flush=True)
    del warm,samples
    torch.save(dict(vocab=vocab,state=model.reader.state_dict()),out/'reader.pt')
    start={k:p.detach().cpu().clone() for k,p in base.named_parameters()}
    opt=torch.optim.AdamW([dict(params=model.reader.parameters(),lr=.0002),
                           dict(params=model.project.parameters(),lr=.003),
                           dict(params=model.net.parameters(),lr=.00008)],weight_decay=.01)
    val=validation()
    best=None
    log=[]
    for i in range(steps):
        model.train()
        chosen=rng.sample(rows,12)
        args=batch([r.text for r in chosen],vocab,device)
        answers=torch.tensor([[labels[r.answer][0],tok.eos] for r in chosen],device=device)
        z=model(*args,previous=answers[:,:1],rounds=5)
        loss=F.cross_entropy(z.flatten(0,1),answers.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i==0 or (i+1)%20==0 or i+1==steps:
            score=metric(model,tok,val)
            with torch.no_grad():
                inputs=batch([r.text for r in val],vocab,device)
                y=torch.tensor([[labels[r.answer][0],tok.eos] for r in val],device=device)
                logit=model(*inputs,previous=y[:,:1])
                val_loss=float(F.cross_entropy(logit.flatten(0,1),y.flatten()))
            score["nll"]=val_loss
            rank=(score["both"],score["correct"],-val_loss)
            log.append(dict(step=i+1,loss=loss.item(),validation=score))
            if best is None or rank>best:
                best=rank
                selected=i+1
                atomic(out/"model.pt",dict(weights=model.state_dict(),config=base.config,words=tok.words,
                                            vocab=vocab,step=selected))
            print("Joint",i+1,round(loss.item(),4),score,flush=True)
    model.load_state_dict(torch.load(out/"model.pt",map_location=device,weights_only=True)["weights"])
    del opt
    delta={k:int((p.detach().cpu()!=start[k]).sum()) for k,p in model.net.named_parameters()}
    report=dict(steps=steps,presteps=presteps,selected=selected,seed=seed,train=len(rows),teacher_rows=512,
                validation=log,changed=sum(delta.values()),change_by_tensor=delta,
                total=sum(p.numel() for p in model.parameters()),base=sum(p.numel() for p in base.parameters()))
    (out/"training.json").write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument('initial')
    parser.add_argument('out')
    parser.add_argument('--device',default="cpu")
    parser.add_argument('--steps',type=int,default=120)
    parser.add_argument('--presteps',type=int,default=340)
    train(**vars(parser.parse_args()))

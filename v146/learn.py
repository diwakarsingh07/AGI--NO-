"""Adapt novel vocabulary from role-annotated sentences without changing old embeddings."""
from pathlib import Path
import json
import statistics
import time
import torch
import torch.nn.functional as F
from torch import nn

from .model import RecurrentText,segment,batch,load_model
from .runtime import save,support,supported,compact,load
from .data import training,generate
from .evaluate import tests,summary


def teach(reader,vocab,groups,frames,steps=90):
    # X is the earlier entity, Y is the later one. Questions receive the same annotation.
    if not 1<=steps<=500 or not 2<=len(frames)<=32:
        raise ValueError("Provide 2..32 annotated frames and 1..500 training steps")
    rows=[]
    for frame in frames:
        seg=segment(frame+" X before Y." if frame.endswith("?") else frame+" Is X before Y?")
        row=seg[0]
        if len(seg)!=2 or row.count("x")!=1 or row.count("y")!=1:
            raise ValueError("Supply a single sentence with one X and one Y")
        rows.append(row)
    if not any(r[-1]=='?' for r in rows) or not any(r[-1]=='.' for r in rows):
        raise ValueError("Teach both statements and questions")
    fresh=sorted(set(w for r in rows for w in r)-set(vocab)-{'x','y'})
    if not 1<=len(fresh)<=32:raise ValueError("Expected 1..32 new vocabulary entries")
    new_vocab=dict(vocab)
    for w in fresh:new_vocab[w]=len(new_vocab)+2
    device=next(reader.parameters()).device
    forms=[shape_for(r,new_vocab) for r in rows]
    if any(f.count("#")!=2 for f in forms) or any(f in g for g in groups for f in forms):
        raise ValueError("Use distinct lexical forms for the new domain")
    new=RecurrentText(len(new_vocab)+2).to(device)
    with torch.no_grad():
        new.words.weight[:len(vocab)+2].copy_(reader.words.weight)
    for name in ("encode","roles","cell"):
        getattr(new,name).load_state_dict(getattr(reader,name).state_dict())
    new.requires_grad_(False)
    init=reader.words.weight[2:].detach().mean(0).expand(len(fresh),-1)
    learned=nn.Parameter(init.clone())
    opt=torch.optim.Adam([learned],lr=.12)
    x=torch.tensor([[new_vocab.get(w,1) for w in r]+[0]*(10-len(r)) for r in rows],device=device)
    y=torch.zeros(len(rows),10,4,device=device)
    for i,r in enumerate(rows):
        off=2 if r[-1]=="?" else 0
        y[i,r.index("x"),off]=1
        y[i,r.index("y"),off+1]=1
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        embedding=torch.cat((reader.words.weight.detach(),learned),dim=0)
        z,_=new.encode(F.embedding(x,embedding))
        logits=new.roles(z)
        loss=F.binary_cross_entropy_with_logits(logits,y,pos_weight=y.new_tensor(6.))
        loss.backward()
        opt.step()
    with torch.no_grad():
        new.words.weight[-len(fresh):].copy_(learned)
        actual=new.roles(new.encode(new.words(x))[0])
        if ((actual>0)!=(y>0)).any():
            raise ValueError("Unable to fit all examples. Original retained.")
    return new.eval(),new_vocab,groups+[forms]


def shape_for(row,vocab):
    return ' '.join(w if w in vocab else '#' for w in row)


FRAMES=["X predates Y.","Y succeeds X.","Does X predate Y?","Does Y succeed X?"]


def build(folder,device="cpu",seed=146):
    folder=Path(folder)
    model,_=load_model(folder/"model.pt",device)
    reader=model.reader.eval()
    vocab=model.vocab
    groups=support([r.text for r in training(seed,1024)],vocab)
    save(reader,vocab,groups,folder/"compact.pt")
    new,v2,g2=teach(reader,vocab,groups,FRAMES)
    save(new,v2,g2,folder/"adapted.pt")
    new,v2,g2=load(folder/"adapted.pt",device)
    def score(net,lex,rows):
        return summary(rows,predict(net,lex,rows))
    def predict(net,lex,rows):
        return sum((compact(net,lex,[q for q,y in rows[i:i+16]]) for i in range(0,len(rows),16)),[])
    base=tests()
    stats={}
    for k,rows in base.items():
        a=predict(reader,vocab,rows)
        b=predict(new,v2,rows)
        stats[k]=dict(original=summary(rows,a),adapted=summary(rows,b),changed=sum(x!=y for x,y in zip(a,b)),
                      supported=sum(supported(q,vocab,groups) for q,y in rows),
                      supported_after=sum(supported(q,v2,g2) for q,y in rows))
    held={}
    for i,case in enumerate(("connected","unknown","conflict","branch")):
        rows=[(r.text,r.answer) for r in generate(97740+i,24,"fresh"+str(i),12,"blind",case,True)]
        held[case]=dict(before=score(reader,vocab,rows),after=score(new,v2,rows))
    controls=["Tom likes Sid. Sid likes Max. Is Tom before Max?",
              "A is heavier than B. B is taller than C. Is A taller than C?",
              "Z before Y. Is Z before Z?", "X is not before Y. Is X before Y?",
              "X after Y. Is X above Y?", "Explain inertia.","E before F. F trails G. Is E before G?"]
    result=dict(reader_parameters=sum(p.numel() for p in reader.parameters()),groups=groups,
                new_parameters=(len(v2)-len(vocab))*16,frames=FRAMES,tests=stats,
                held=held,negative_controls=len(controls),unsupported_accepted=sum(
                supported(q,v2,g2) for q in controls))
    (folder/"transfer.json").write_text(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    import sys
    r=build(sys.argv[1])
    print({k:(v['before']['correct'],v['after']['correct']) for k,v in r['held'].items()})

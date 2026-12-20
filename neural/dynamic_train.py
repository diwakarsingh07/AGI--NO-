"""Full-weight training on public text, math, science and paired sequence questions."""
from collections import Counter
from pathlib import Path
import random
import os
import json
import hashlib
import math
import tempfile
import torch
from torch.nn import functional as F

from neural.dynamic import DynamicDecoder, Session, Tokenizer, load
from neural.combo_data import public_cache, PARTS, SOURCES

PROFILES = {"smoke":(3,2,1,96), "pilot":(2400,12,2,96), "long":(12000,12,2,96)}
FAMILIES = ["story","education","math","science","order","memory"]
MIX = [(40,40,4,4,6,6),(20,25,12,10,16,17),(12,18,15,10,22,23)]


def pairs(seed,count,depth=None):
    rng = random.Random(seed)
    order, memory = [], []
    for i in range(count):
        n = depth or rng.choice([2,3,4,5])
        ids = rng.sample(range(100), n+1)
        names = [f"N{k:02}" for k in ids]
        links = [f"{a} before {b}." for a,b in zip(names,names[1:])]
        rng.shuffle(links)
        a,b = sorted(rng.sample(range(n+1),2))
        for j,k,y in [(a,b,"YES"),(b,a,"NO")]:
            order.append([" ".join(links)+f" Is {names[j]} before {names[k]}?",y])
        subject, other = names[:2]
        u,v = rng.sample(["red","blue","green","gold","white","black","orange","pink"],2)
        for y,d in [(u,v),(v,u)]:
            facts = [f"{subject} has {y}.",f"{other} has {d}."]
            if i%2:
                facts.reverse()
            q = f"What does {subject} have?" if i%3 else f"{subject} ke paas kya hai?"
            memory.append([" ".join(facts)+" "+q,y])
    return order,memory


def data(root,profile):
    smoke = profile=="smoke"
    raw = {} if smoke else public_cache(root,profile,final_only=True)  # legacy 192-position experiment only
    sets = {part:{k:d[part] for k,d in raw.items()} for part in PARTS}
    seen = set()
    for i,part in enumerate(PARTS):
        n = (32 if smoke else 6000) if not i else (4 if smoke else 64)
        order,memory = pairs(307+i,n)
        for kind,rows in (("order",order),("memory",memory)):
            kept = []
            for j in range(0,len(rows),2):
                prompts = {p for p,_ in rows[j:j+2]}
                if seen.isdisjoint(prompts):
                    kept.extend(rows[j:j+2])
                    seen.update(prompts)
            sets[part][kind]=kept
    sets["test"]["long_order"] = pairs(779,4 if smoke else 64,9)[0]
    return sets


def encode(data,tok,span):
    out = {}
    for part,families in data.items():
        out[part] = {}
        for name,rows in families.items():
            packed = []
            for q,a in rows:
                prefix = [tok.bos]+(tok.encode(q+"\n") if q else [])
                ids = prefix+tok.encode(a)+[tok.eos]
                if q and len(ids)>2*span+1:
                    if name in ("math","science"):
                        continue
                    raise ValueError(f"Increase span for {name}")
                packed.append((ids,len(prefix)-1))
            if not packed:
                raise ValueError(f"No rows fit for {part} {name}")
            out[part][name] = packed
            print(part,name,len(packed),"usable of",len(rows),flush=True)
    return out


def batch(rows,span,device,rng=None):
    seqs,labels = [],[]
    for ids,start in rows:
        shift = rng.randrange(max(1,len(ids)-2*span)) if rng else 0
        ids = ids[shift:shift+2*span+1]
        seqs.append(ids[:-1])
        labels.append([-100]*start+ids[start+1:])
    length = max(map(len,seqs))
    def tensor(rows,pad):
        return torch.tensor([r+[pad]*(length-len(r)) for r in rows],device=device)
    return tensor(seqs,0),tensor(labels,-100)


def loss(net,x,y,span):
    state,total = None,0.
    # Even short training prompts must send gradients across a memory boundary.
    chunk = span if x.size(1)>span else max(1,(x.size(1)+1)//2)
    for j in range(0,x.size(1),chunk):
        logits,state = net.stream(x[:,j:j+chunk],state,limit=span,detach=False)
        total = total+F.cross_entropy(logits.flatten(0,1).float(),y[:,j:j+chunk].flatten(),reduction="sum")
    return total,(y!=-100).sum()


def atomic(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        torch.save(data,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


@torch.no_grad()
def scores(net,encoded,span,device,n):
    net.eval()
    out={}
    for name,rows in encoded.items():
        total=tokens=0
        for j in range(0,min(len(rows),n),4):
            value,count=loss(net,*batch(rows[j:min(j+4,n)],span,device),span)
            total+=float(value)
            tokens+=int(count)
        out[name]=total/tokens
    return out


def train(base,profile="pilot",stop=None,initial=None,guarded=False):
    steps,size,accum,span = PROFILES[profile]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device=="cpu" and profile!="smoke" and stop is None:
        raise RuntimeError("Use a GPU for the pilot or select smoke for a CPU check")
    root=Path(base)/profile
    (root/"data").mkdir(parents=True,exist_ok=True)
    torch.manual_seed(307)
    raw=data(root/"data",profile)
    digest=hashlib.sha256()
    for part in PARTS:
        for name,rows in raw[part].items():
            digest.update((part+name).encode())
            for row in rows:
                digest.update(json.dumps(row).encode())
    key=(profile,steps,size,accum,span,digest.hexdigest())
    if guarded:
        from v102.adapt import exact, objective as weighted_loss, rank_base
        key=("guarded-v2",)+key
    last,bestfile=root/"resume.pt",root/"best.pt"
    old=None
    if last.exists():
        old=torch.load(last,map_location="cpu",weights_only=True)
        tok=Tokenizer(old["words"])
        net=DynamicDecoder(**old["config"])
    elif initial:
        net,tok=load(initial)
    else:
        tok=Tokenizer.fit(s for rows in raw["train"].values() for pair in rows for s in pair)
        net=DynamicDecoder()
    encoded=encode(raw,tok,span)
    net=net.to(device)
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert params==33615360 and all(p.requires_grad for p in net.parameters())
    print("Trainable",params,"Frozen 0",device,flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.05)
    fp16=device=="cuda" and not torch.cuda.is_bf16_supported()
    scaler=torch.amp.GradScaler("cuda",enabled=fp16)
    start,best,logs,counts=0,math.inf,[],Counter()
    if guarded:
        best=(math.inf,)*5
    changes={}
    if old is not None:
        if old["key"]!=key or old["words"]!=tok.words:
            raise ValueError("Data or config changed. Use a new run directory.")
        net.load_state_dict(old["weights"])
        opt.load_state_dict(old["optimizer"])
        if fp16 and old["scaler"]:
            scaler.load_state_dict(old["scaler"])
        start,best,logs,changes=old["step"],old["best"],old["logs"],old["changes"]
        counts.update(old["counts"])
        del old
        print("Resuming step",start,flush=True)
    cap=2 if profile=="smoke" else 32
    def validate(step):
        val=scores(net,encoded["validation"],span,device,cap)
        mean=sum(val.values())/len(val)
        logs.append(dict(step=step,macro_loss=mean,by_family=val))
        print("Step",step,"validation",round(mean,5),flush=True)
        if guarded:
            answers=exact(net,tok,raw["validation"],min(cap,8),span)
            logs[-1]["answers"]=answers
            print("Validation exact", {k:a["correct"] for k,a in answers.items()},flush=True)
            return rank_base(answers,mean)
        return mean
    if start==0:
        initial_score=validate(0)
        if initial:
            best=initial_score
            atomic(bestfile,dict(config=net.config,weights=net.state_dict(),words=tok.words,step=0,validation_loss=logs[-1]["macro_loss"]))
    until=min(stop or steps,steps)
    for step in range(start+1,until+1):
        net.train()
        rng=random.Random(307+step)
        phase=0 if step<=.45*steps else 1 if step<=.8*steps else 2
        weights=MIX[phase] if profile!="smoke" else [0,0,0,0,1,1]
        lr=3e-4*min(1,step/max(1,steps*.04))*(.55+.45*math.cos(math.pi*step/steps))
        for group in opt.param_groups:
            group["lr"]=lr
        for attempt in range(10):
            opt.zero_grad(set_to_none=True)
            used=Counter()
            for _ in range(accum):
                name=rng.choices(FAMILIES,weights=weights)[0]
                rows=encoded["train"][name]
                x,y=batch(rng.choices(rows,k=size),span,device,rng)
                with torch.autocast(device,dtype=torch.float16 if fp16 else torch.bfloat16,enabled=device=="cuda"):
                    if guarded:
                        value,num=weighted_loss(net,x,y,span,tok.eos,name not in ("education","story"))
                        objective=value/accum
                    else:
                        value,num=loss(net,x,y,span)
                        objective=value/num/accum
                scaler.scale(objective).backward()
                used[name]+=int(num)
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=not fp16)
            if step==1:
                before={k:v.detach().clone() for k,v in net.named_parameters()}
            scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale()>=scale:
                break
        else:
            raise RuntimeError("Repeated gradient overflow")
        counts.update(used)
        if step==1:
            for k,p in net.named_parameters():
                if p.grad is None:
                    raise RuntimeError("Missing gradient "+k)
                changes[k]=float((p.detach()-before[k]).abs().max())
            del before
            assert all(changes[f"blocks.{i}.self_attn.in_proj_weight"]>0 for i in range(9))
            print("Verified parameter changes in all nine attention blocks",flush=True)
        if step%25==0 or step==1:
            print(step, "of",steps,"supervised tokens",sum(counts.values()),"grad norm",round(float(norm),3),flush=True)
        if step%200==0 or step==until:
            mean=validate(step)
            ck=dict(weights=net.state_dict(),config=net.config,words=tok.words,step=step,validation_loss=logs[-1]["macro_loss"])
            if mean<best:
                best=mean
                atomic(bestfile,ck)
            atomic(last,dict(**ck,key=key,optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                             logs=logs,best=best,counts=dict(counts),changes=changes))
    if until<steps:
        return root
    bestck=torch.load(bestfile,map_location="cpu",weights_only=True)
    net.load_state_dict(bestck["weights"])
    net.eval()
    report=dict(guarded=guarded,profile=profile,trainable=params,frozen=0,first_step_max_change=changes,
                best_step=bestck["step"],validation=logs,token_counts=dict(counts),
                sources=SOURCES if profile!="smoke" else {},data_digest=key[-1],
                test_loss=scores(net,encoded["test"],span,device,cap),raw={})
    for family,rows in raw["test"].items():
        if family in ("story","education"):
            continue
        wins=[]; outputs=Counter()
        for q,a in rows[:4 if profile=="smoke" else 64]:
            text=Session(net,tok,limit=span).reply(q,12).strip()
            wins.append(text==a)
            outputs[text]+=1
        stat=dict(correct=sum(wins),total=len(wins),frequent=outputs.most_common(4))
        if family in ("order","long_order","memory"):
            stat.update(both=sum(a and b for a,b in zip(wins[::2],wins[1::2])),pairs=len(wins)//2)
        report["raw"][family]=stat
        print(family,stat,flush=True)
    (root/"results.json").write_text(json.dumps(report,indent=2))
    return root

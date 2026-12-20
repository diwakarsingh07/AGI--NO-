"""Guarded multi-domain updates to the middle partition of JARVIS."""
from pathlib import Path
import random
import torch

from neural.dynamic import load
from torch.nn import functional as F
from neural.dynamic_train import atomic, batch, data, encode, loss, scores
from neural.hybrid import Slices, changed, counts


def acceptable(base, best, candidate):
    # Never trade a regression on a calibration family for a lower mean.
    return (candidate.keys() == base.keys()
            and all(0 <= v <= base[k] for k, v in candidate.items())
            and sum(candidate.values()) < sum(best.values()))


def generation_ok(prev, candidate):
    return prev.keys()==candidate.keys() and all(
        a["total"] == prev[k]["total"] and a["empty"] < a["total"]
        and a["empty"] <= prev[k]["empty"] and a["correct"] >= prev[k]["correct"]
        and not a.get("collapsed",False)
        and a.get("both",0) >= prev[k].get("both",0) for k,a in candidate.items())


def objective(net, x, y, span, eos, is_answer):
    if not is_answer:
        total, n = loss(net,x,y,span)
        return total/n, n
    # EOS is half of the labels on one-token answers. Reduce its gradient share.
    chunk = span if x.size(1)>span else max(1,(x.size(1)+1)//2)
    state = None
    logits = []
    for j in range(0,x.size(1),chunk):
        z,state = net.stream(x[:,j:j+chunk],state,limit=span,detach=False)
        logits.append(z)
    pred = torch.cat(logits,dim=1).flatten(0,1).float()
    values = F.cross_entropy(pred,y.flatten(),reduction="none").view_as(y)
    weight = torch.where(y==eos,.12,1.)*(y!=-100)
    return (values*weight).sum()/weight.sum(), (y!=-100).sum()


@torch.no_grad()
def generate_batch(net,tok,questions,span,limit=10):
    # Equal-length buckets keep padding out of the causal history.
    result = [None]*len(questions)
    groups = {}
    for i,q in enumerate(questions):
        ids = [tok.bos]+tok.encode(q+"\n")
        groups.setdefault(len(ids),[]).append((i,ids))
    device = net.token.weight.device
    for entries in groups.values():
        for j in range(0,len(entries),16):
            rows = entries[j:j+16]
            x = torch.tensor([r[1] for r in rows],device=device)
            width = net.config["context"]-span
            state = None
            for start in range(0,x.size(1),width):
                z,state = net.stream(x[:,start:start+width],state,limit=span)
            seq = [[] for _ in rows]
            done = set()
            for t in range(limit):
                ids = z[:,-1,2:259+len(tok.words)].argmax(-1)+2
                for i,token in enumerate(ids.tolist()):
                    if token == tok.eos:
                        done.add(i)
                    if i not in done:
                        seq[i].append(token)
                if len(done)==len(rows) or t+1==limit:
                    break
                z,state = net.stream(ids[:,None],state,limit=span)
            for (i,_),tokens in zip(rows,seq):
                result[i] = tok.decode(tokens).strip()
    return result


@torch.no_grad()
def exact(net, tok, raw, limit, span, offset=0, tokens=10):
    net.eval()
    result = {}
    for family, rows in raw.items():
        if family in ("education", "story"):
            continue
        chosen = rows[offset:offset+limit]
        if not chosen:
            raise ValueError("Insufficient rows for exact evaluation")
        responses = generate_batch(net,tok,[q for q,_ in chosen],span,tokens)
        wins = [r==a for r,(_,a) in zip(responses,chosen)]
        samples = responses[:2]
        score = dict(correct=sum(wins), total=len(wins), empty=responses.count(""), examples=samples)
        if family in ("order", "memory", "long_order"):
            score.update(pairs=len(wins)//2, both=sum(a and b for a,b in zip(wins[::2],wins[1::2])))
        score["distinct"] = len(set(responses))
        score["collapsed"] = len({a for _,a in chosen}) > 1 and score["distinct"] < 2
        result[family] = score
    return result


def improve(checkpoint, out, cache, profile="pilot", steps=300, cap=64, batch_size=6,
            generation_limit=32, device="cpu", seed=427, test_offset=0):
    out = Path(out)
    if out.exists() or min(steps, cap, batch_size, generation_limit) < 1:
        raise ValueError("Use a new output filename and positive training settings")
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net, tok = load(checkpoint)
    net.to(device)
    original = {k:p.detach().clone() for k,p in net.named_parameters()}
    partitions = Slices(net, "adaptive")
    optimizer = torch.optim.AdamW(partitions.params, lr=5e-5)
    raw = data(cache, profile)
    span = 96
    examples = encode(raw, tok, span)
    if test_offset < 0 or any(len(v)<=test_offset for v in examples["test"].values()):
        raise ValueError("Test offset outside split")
    def validation():
        return scores(net, examples["validation"], span, device, cap)
    def guard():
        return exact(net,tok,raw["validation"],min(cap,4),span,tokens=5)
    def held_out():
        return dict(nll=scores(net, {k:v[test_offset:] for k,v in examples["test"].items()}, span, device, cap),
                    exact=exact(net, tok, raw["test"], generation_limit, span, test_offset))
    base = best = current = validation()
    original_answers = best_answers = guard()
    best_step = 0
    history = []
    used = {k:0 for k in base}
    def save():
        atomic(out, dict(weights=net.state_dict(), words=tok.words, config=net.config,
                         validation=best, step=best_step, hybrid_counts=counts(net)))
    save()
    names = list(base)
    interval = max(1, min(50, steps//4))
    for i in range(steps):
        # Guarantee replay of every domain. Use spare slots for relative regressions.
        if i % (len(names)+2) == 0:
            rng.shuffle(names)
        position = i % (len(names)+2)
        key = names[position] if position < len(names) else max(
            names, key=lambda k: current[k] / max(base[k], 1e-8))
        net.train()
        rows = rng.choices(examples["train"][key], k=batch_size)
        target, n = objective(net, *batch(rows, span, device, rng), span, tok.eos, key not in ("education","story"))
        partitions.update(target, optimizer)
        used[key] += int(n)
        if i == 0 or (i+1) % interval == 0 or i+1 == steps:
            current = validation()
            responses = guard()
            if acceptable(base, best, current) and generation_ok(best_answers,responses):
                best_answers = responses
                best, best_step = current, i+1
                save()
            history.append(dict(step=i+1, loss=current, selected=best_step, answers=responses))
            print("Step", i+1, "mean calibration loss", round(sum(current.values())/len(current),4),
                  "selected", best_step, flush=True)
    trial = changed(original, net)
    if trial["stable"] or trial["fast"] or not trial["adaptive"]:
        raise RuntimeError("Parameter isolation check failed")
    # No access to benchmark scores during training or checkpoint selection.
    net.load_state_dict(original)
    before = held_out()
    net.load_state_dict(torch.load(out, map_location=device, weights_only=True)["weights"])
    return dict(counts=counts(net), selected=best_step, steps=steps, seed=seed,
                calibration_cap=cap, supervised_tokens=used, batch_size=batch_size,
                test_nll_rows={k:min(cap,len(v)-test_offset) for k,v in examples["test"].items()},
                test_offset=test_offset, initial_answers=original_answers, initial_validation=base, history=history, trial_changed=trial,
                saved_changed=changed(original, net), before=before, after=held_out())


def rank_base(answers,mean):
    """Lower is better. Prefer functional answers over a low loss from early stopping."""
    correct = sum(a["correct"] for a in answers.values())
    pairs = sum(a.get("both",0) for a in answers.values())
    blank = sum(a["empty"] for a in answers.values())
    collapsed = sum(a.get("collapsed",False) for a in answers.values())
    return (collapsed,-correct,-pairs,blank,mean)

"""Hybrid adaptation for a trained DynamicDecoder. Partition tied weights once."""
import copy
from pathlib import Path
import random

import torch

from neural.dynamic import Session, load
from neural.dynamic_train import atomic, batch, loss, pairs, encode, scores


def layout(model):
    params = dict(model.named_parameters())
    total = sum(p.numel() for p in params.values())
    edges = (0, total*7//10, total*9//10, total)
    groups = {k: {} for k in ("stable", "adaptive", "fast")}
    pos = 0
    for name, p in params.items():
        for group, a, b in zip(groups.values(), edges, edges[1:]):
            lo, hi = max(0,a-pos), min(p.numel(),b-pos)
            if hi > lo:
                group[name] = (lo,hi)
        pos += p.numel()
    return groups


def counts(model):
    return {k: sum(b-a for a,b in g.values()) for k,g in layout(model).items()}


class Slices:
    """Only the selected storage slices participate in optimizer updates and decay."""
    def __init__(self, net, group):
        self.net = net
        self.items = []
        selected = layout(net)[group]
        for name, p in net.named_parameters():
            if name in selected:
                p.requires_grad_(True)
                start, end = selected[name]
                v = torch.nn.Parameter(p.detach().view(-1)[start:end])
                self.items.append((p,start,end,v))
            elif p.requires_grad:
                p.requires_grad_(False)
        self.params = [v for _,_,_,v in self.items]

    def update(self, objective, optimizer):
        self.net.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        for p,start,end,v in self.items:
            v.grad = p.grad.detach().reshape(-1)[start:end].clone()
        torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
        optimizer.step()
        self.net.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)


def changed(before, model):
    after = dict(model.named_parameters())
    return {k:sum(int(torch.count_nonzero(
        before[name].reshape(-1)[a:b] != after[name].detach().reshape(-1)[a:b]))
        for name,(a,b) in group.items()) for k,group in layout(model).items()}


def specialize(checkpoint, output, steps=300, device="cpu"):
    """Train the middle 20% and retain the better checkpoint on fixed calibration cases."""
    if steps < 1 or Path(output).exists():
        raise ValueError("Choose a fresh output and positive steps")
    model,tok = load(checkpoint)
    model.to(device)
    before = {k:p.detach().clone() for k,p in model.named_parameters()}
    part = Slices(model,"adaptive")
    opt = torch.optim.AdamW(part.params,lr=5e-5)
    span = 96
    seen = {q for seed,n in [(307,6000),(308,64),(309,64)]
            for family in pairs(seed,n) for q,_ in family}
    def questions(seed,n):
        data = {}
        for name,rows in zip(("order","memory"),pairs(seed,n)):
            data[name] = []
            for i in range(0,len(rows),2):
                prompts = {q for q,_ in rows[i:i+2]}
                if seen.isdisjoint(prompts):
                    data[name].extend(rows[i:i+2])
                    seen.update(prompts)
        return data
    rows = encode({"train":questions(8201,2400),"val":questions(8202,64),
                   "test":questions(8203,64)},tok,span)
    def measure(split):
        return scores(model,rows[split],span,device,4 if steps<10 else 64)
    baseline = best = measure("val")
    initial_test = measure("test")
    best_step = 0
    def save():
        atomic(Path(output),dict(config=model.config,words=tok.words,weights=model.state_dict(),
                                 step=best_step,hybrid_counts=counts(model),validation=best))
    save()
    for step in range(1,steps+1):
        model.train()
        rng = random.Random(6200+step)
        examples = rng.choices(rows["train"]["memory" if step%2 else "order"],k=8)
        value,num = loss(model,*batch(examples,span,device),span)
        part.update(value/num,opt)
        if step%50==0 or step==steps:
            val = measure("val")
            print("Adaptive step",step,val,flush=True)
            if sum(val.values())<sum(best.values()) and all(val[k]<=baseline[k] for k in val):
                best,best_step = val,step
                save()
    updates = changed(before,model)
    if updates["stable"] or updates["fast"] or not updates["adaptive"]:
        raise RuntimeError("Partition verification failed")
    model.load_state_dict(torch.load(output,map_location=device,weights_only=True)["weights"])
    return dict(counts=counts(model),trial_changed=updates,selected_step=best_step,
                saved_changed=changed(before,model),before=initial_test,after=measure("test"))


class HybridSession(Session):
    """Fast updates live on private copies of the last blocks. Base must remain immutable."""
    def __init__(self, base, tokenizer, limit=64, graph_dir=None):
        if base.training or any(p.requires_grad for p in base.parameters()):
            raise ValueError("Use a read-only base via model.eval().requires_grad_(False)")
        self.base = base
        self.graph = None
        if graph_dir is not None:
            from v100.memory import Memory
            self.graph = Memory(Path(graph_dir))
        super().__init__(base,tokenizer,limit)

    def reset(self):
        super().reset()
        self.model = self.base
        self.part = None
        self.verified = []

    def _fork(self):
        if self.part is not None:
            return
        # Shallow copy the container and isolate every module holding a fast slice.
        model = copy.copy(self.base)
        model._modules = self.base._modules.copy()
        selected = layout(model)["fast"]
        ids = {int(k.split(".")[1]) for k in selected if k.startswith("blocks.")}
        if not all(k.startswith(("blocks.","norm.")) for k in selected):
            raise ValueError("Unsupported architecture for fast updates")
        model.blocks = torch.nn.ModuleList([copy.deepcopy(block) if i in ids else block
                                            for i,block in enumerate(self.base.blocks)])
        model.norm = copy.deepcopy(self.base.norm)
        self.model = model
        self.part = Slices(model,"fast")

    def adapt(self, prompt, answer):
        """One supervised step. Require improved target loss and bounded replay loss."""
        if not prompt.strip() or not answer.strip() or len(self.verified)>=16:
            raise ValueError("Supply a verified example, up to 16 per session")
        if any(q==prompt and a!=answer for q,a in self.verified):
            return {"accepted":False,"reason":"conflicting label"}
        examples = self.verified+[(prompt,answer)]
        rows = []
        for q,a in examples:
            prefix = [self.tok.bos]+self.tok.encode(q+"\n")
            ids = prefix+self.tok.encode(a)+[self.tok.eos]
            if len(ids)>2*self.limit+1:
                raise ValueError("Shorten the correction")
            rows.append((ids,len(prefix)-1))
        self._fork()
        device = self.model.token.weight.device
        def losses():
            values = []
            for row in rows:
                value,num = loss(self.model,*batch([row],self.limit,device),self.limit)
                values.append(value/num)
            return torch.stack(values)
        old = [p.detach().clone() for p in self.part.params]
        accept = False
        try:
            first = losses()
            prior = first.detach()
            opt = torch.optim.SGD(self.part.params,lr=.01)
            self.part.update(first.mean(),opt)
            with torch.no_grad():
                final = losses()
            accept = bool(torch.isfinite(final).all() and final[-1]<prior[-1]
                          and (final[:-1]<=prior[:-1]+.01).all())
        finally:
            if not accept:
                with torch.no_grad():
                    for p,v in zip(self.part.params,old):
                        p.copy_(v)
        if accept:
            self.verified = examples
            # Old hidden states and one-token edits were computed with different weights.
            super().reset()
        return dict(accepted=accept,before=float(prior[-1]),after=float(final[-1] if accept else prior[-1]))

    def answer(self, question, given, goal):
        if self.graph is not None:
            result = self.graph.infer(given,goal)
            if result["status"] in ("given","derived"):
                return dict(source="graph",answer=goal,proof=result["proof"])
        return dict(source="unverified decoder",answer=self.reply(question))

"""Learned text recurrence and decoder soft prefix. No planner, graph or lookup tools."""
import re
import torch
from torch import nn
import torch.nn.functional as F
from neural.dynamic import DynamicDecoder
from neural.tokenizer import Tokenizer

WIDTH=10


def segment(text):
    if not isinstance(text,str) or not 1<=len(text)<=4096:
        raise ValueError("Supply 1..4096 characters")
    spans=re.findall(r"[^.!?;]+[.!?;]",text.strip())
    if ''.join(spans)!=text.strip() or not 2<=len(spans)<=48 or len([s for s in spans if s.endswith('?')])!=1:
        raise ValueError("Expected 2..48 short sentences including one question")
    tokens=[re.findall(r"[\w-]+|[.!?;]",line.casefold()) for line in spans]
    if any(not 2<=len(row)<=WIDTH for row in tokens):
        raise ValueError("Use 1..9 words per sentence")
    return tokens


def batch(texts,vocab,device="cpu"):
    rows=[segment(t) for t in texts]
    n=max(map(len,rows))
    lex,ids=[],[]
    for sample in rows:
        mapping={}
        a,b=[],[]
        for row in sample:
            a.extend(vocab.get(w,1) for w in row)
            b.extend(mapping.setdefault(w,len(mapping)+1) for w in row)
            a.extend([0]*(WIDTH-len(row)))
            b.extend([0]*(WIDTH-len(row)))
        lex.append(a+[0]*(n*WIDTH-len(a)))
        ids.append(b+[0]*(n*WIDTH-len(b)))
    return tuple(torch.tensor(x,device=device).view(len(rows),n,WIDTH) for x in (lex,ids))


class RecurrentText(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.words=nn.Embedding(size,16,padding_idx=0)
        self.encode=nn.GRU(16,24,batch_first=True,bidirectional=True)
        self.roles=nn.Linear(48,4)
        self.cell=nn.Sequential(nn.Linear(3,12),nn.Tanh(),nn.Linear(12,1))

    def forward(self,lex,ids,rounds=None,trace=False):
        b,s,w=lex.shape
        z,_=self.encode(self.words(lex).reshape(b*s,w,-1))
        logits=self.roles(z).reshape(b,s,w,4)
        gates=logits.sigmoid()*(ids!=0)[...,None]
        addr=ids.flatten(1).unsqueeze(-1).expand(-1,-1,2)
        def share(h):
            # Group only by repeated word identity. No entity list or relation labels at inference.
            merged=h.new_zeros((b,s*w+1,2)).scatter_reduce(1,addr,h.flatten(1,2),'amax')
            return merged.gather(1,addr).reshape(b,s,w,2)*(ids!=0)[...,None]
        h=share(gates[...,2:])
        history=[h]
        for _ in range(s if rounds is None else rounds):
            local=(gates[...,:1]*h).amax(dim=2,keepdim=True).expand_as(h)
            x=torch.stack((h,local,gates[...,1:2].expand_as(h)),dim=-1)
            h=share(self.cell(x).squeeze(-1).sigmoid())
            if trace:history.append(h)
        summary=torch.einsum("bswi,bswj->bij",gates[...,2:],h).flatten(1)
        if trace:return summary,logits,history
        return summary


class ReasonDecoder(nn.Module):
    """Same nine transformer blocks, tied LM head and vocabulary as V145."""
    def __init__(self,net,vocab):
        super().__init__()
        self.net=net
        self.reader=RecurrentText(len(vocab)+2)
        self.project=nn.Sequential(nn.Linear(4,64),nn.Tanh(),nn.Linear(64,net.config['width']))
        self.vocab=vocab

    def forward(self,lex,ids,previous=None,rounds=None,disable=False):
        h=self.reader(lex,ids,rounds)
        if disable:h=torch.zeros_like(h)
        x=self.project(h).unsqueeze(1)*.12
        if previous is not None:
            x=torch.cat([x,self.net.token(previous)],1)
        n=x.shape[1]
        p=torch.arange(n,device=x.device)
        x=x+self.net.position(p)
        for layer in self.net.blocks:
            x=layer(x,src_mask=p[:,None]<p[None,:])
        return F.linear(self.net.norm(x),self.net.token.weight)

    @torch.no_grad()
    def generate(self,texts,tok,limit=6,rounds=None,disable=False):
        self.eval()
        args=batch(texts,self.vocab,next(self.parameters()).device)
        seq=None
        stopped=[False]*len(texts)
        answers=[[] for _ in texts]
        for i in range(limit):
            logits=self(*args,seq,rounds=rounds,disable=disable)
            token=logits[:,-1,2:259+len(tok.words)].argmax(-1)+2
            seq=token[:,None] if seq is None else torch.cat((seq,token[:,None]),1)
            for j,k in enumerate(token.tolist()):
                if k==tok.eos:stopped[j]=True
                elif not stopped[j]:answers[j].append(k)
            if all(stopped):break
        return [tok.decode(row).strip() for row in answers]


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    model=ReasonDecoder(DynamicDecoder(**ck['config']),ck['vocab'])
    model.load_state_dict(ck['weights'])
    return model.to(device).eval(),Tokenizer(ck['words'])

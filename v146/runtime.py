"""Local-only inference. Phrase support is learned from the training inputs, not from answers."""
import json
import re
import time
from pathlib import Path
import torch
from .model import RecurrentText,segment,batch,load_model

OUTPUTS={(False,False):"unknown",(True,False):"YES",(False,True):"NO",(True,True):"conflict"}


def shape(row,vocab):
    return ' '.join(w if w in vocab else '#' for w in row)


def support(texts,vocab):
    # Find connected groups of co-occurring forms using only the supplied training text.
    groups=[]
    for text in texts:
        s=set(shape(row,vocab) for row in segment(text))
        rest=[]
        for g in groups:
            if g&s:s.update(g)
            else:rest.append(g)
        groups=rest+[s]
    return sorted(sorted(g) for g in groups)


def supported(text,vocab,groups):
    try:
        lines=segment(text)
    except ValueError:
        return False
    if re.search(r"[^\w\s.?!;-]",text):
        return False
    for line in lines:
        names=[w for w in line if w not in vocab]
        if len(names)!=2 or names[0]==names[1]:
            return False
    patterns={shape(row,vocab) for row in lines}
    return any(patterns.issubset(g) for g in groups)


@torch.inference_mode()
def compact(reader,vocab,texts):
    lex,ids=batch(texts,vocab,next(reader.parameters()).device)
    return [OUTPUTS[row[2]>.5,row[1]>.5] for row in reader(lex,ids).tolist()]


def save(reader,vocab,groups,path):
    from neural.dynamic_train import atomic
    atomic(Path(path),dict(reader=reader.state_dict(),vocab=vocab,groups=groups))


def load(path,device="cpu"):
    cfg=torch.load(path,map_location="cpu",weights_only=True)
    r=RecurrentText(len(cfg["vocab"])+2)
    r.load_state_dict(cfg["reader"])
    return r.to(device).eval(),cfg["vocab"],cfg["groups"]


class Engine:
    def __init__(self,folder,mode="compact",device="cpu"):
        root=Path(folder)
        if mode not in ("compact","full","adapted"):
            raise ValueError("Unknown mode")
        self.mode=mode
        self.reader,self.vocab,self.groups=load(root/("adapted.pt" if mode=="adapted" else "compact.pt"),device)
        if mode=="full":
            self.net,self.tok=load_model(root/"model.pt",device)
            if self.net.vocab!=self.vocab:
                raise ValueError("Incompatible files")

    def ask(self,text):
        if not supported(text,self.vocab,self.groups):
            return dict(status="unsupported",answer=None,mode=self.mode)
        if self.mode=="full":
            y=self.net.generate([text],self.tok,limit=4)[0]
        else:
            y=compact(self.reader,self.vocab,[text])[0]
        if y not in OUTPUTS.values():
            return dict(status="invalid",answer=None,mode=self.mode)
        return dict(status="answered" if y in ("YES","NO") else y,answer=y,mode=self.mode)


if __name__=="__main__":
    import argparse,sys
    parser=argparse.ArgumentParser()
    parser.add_argument("question",nargs="?")
    parser.add_argument("--weights",default="weights")
    parser.add_argument("--mode",choices=["compact","full","adapted"],default="compact")
    args=parser.parse_args()
    torch.set_num_threads(1)
    engine=Engine(args.weights,args.mode)
    for q in [args.question] if args.question else sys.stdin:
        print(json.dumps(engine.ask(q.strip())),flush=True)

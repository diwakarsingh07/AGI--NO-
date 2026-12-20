"""Local experiment. Pass the V145 paired.pt to reproduce the released start."""
import json
from pathlib import Path
import torch
from neural.dynamic import DynamicDecoder
from neural.dynamic_train import atomic
from .train import train
from .learn import build
from .evaluate import assess
from .challenges import check


def run(folder,initial=None,device='cpu',seed=146):
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("A new experiment needs a fresh directory")
    if not initial:
        torch.manual_seed(seed)
        net=DynamicDecoder()
        words=json.loads(Path(__file__).with_name('vocab.json').read_text())
        initial=out/'random_start.pt'
        atomic(initial,dict(config=net.config,words=words,weights=net.state_dict()))
        del net
    print("Initial model",initial,flush=True)
    training=train(initial,out,seed=seed,device=device)
    evaluation=assess(initial,out,device)
    transfer=build(out,device,seed)
    challenges=check(out,initial,device)
    return dict(training=training,evaluation=evaluation,transfer=transfer,challenges=challenges)

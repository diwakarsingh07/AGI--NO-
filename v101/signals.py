"""Offline replay, selective classification and per-modality retention gates."""
import os
from pathlib import Path
import tempfile

import numpy as np

from v100 import perception as p

KINDS = ("series","image","audio")


def calibration():
    # Keep absolute units for the numeric sensor. A normalized shape by itself
    # cannot distinguish a tiny random fluctuation from an in-range signal.
    x,y = p.generate(3430, 800, "series")
    means, inverses, constants = [], [], []
    for cls in range(4):
        rows = x[y==cls]
        means.append(rows.mean(0))
        cov = np.cov(rows.T)
        for noise in (0,2,3,4):
            matrix = cov + noise**2*np.eye(8)
            inverses.append(np.linalg.inv(matrix))
            constants.append(np.linalg.slogdet(matrix)[1])
    return dict(centroids=np.stack(means), precision=np.stack(inverses).reshape(4,4,8,8),
                log_det=np.array(constants).reshape(4,4),
                level_floor=np.quantile(x.mean(1),.001)-3)


def support(model, x):
    diff = x[:,None,:] - model["centroids"]
    distances = np.einsum("nci,ckij,ncj->nck",diff,model["precision"],diff,optimize=True)
    log_like = -.5*(distances+model["log_det"])
    logits = np.logaddexp.reduce(log_like,axis=2)
    sorted_scores = np.sort(logits,axis=1)
    # Contrast structured density with an independent Gaussian fitted to this row.
    ratio = logits.max(1)-np.log(4)+4*(1+np.log(x.var(1).clip(min=.01)))
    return (logits.argmax(1), sorted_scores[:,-1]-sorted_scores[:,-2],
            (x.mean(1) >= model["level_floor"]) & (distances.min((1,2)) <= 26), ratio)


def classify(model, x, kind="series", evidence=None):
    proba = p.probs(p.features(x,str(model["mode"])),p.restore(model))
    label = proba.argmax(1)
    normal = p.supported(x,proba,model["means"],model["radii"])
    if "centroids" in model and kind == "series":
        best, gap, in_range, ratio = support(model,x) if evidence is None else evidence
        extra = (gap >= float(model["gap"])) & (proba.max(1) >= .8)
        normal = in_range & (best == label) & (normal | extra) & (ratio >= float(model['ratio']))
    return label, normal


def observe(root, values, kind="series"):
    x = p.observe(values,kind)
    with np.load(Path(root)/"signal.npz",allow_pickle=False) as f:
        label, mask = classify(dict(f),x[None,:],kind)
    return dict(label=p.CLASSES[int(label[0])] if mask[0] else "unknown",
                trajectory=x.tolist())


def metrics(model, batches, evidence=None, previous=None):
    result = {}
    for name, (x,y) in batches.items():
        kind = name if name in KINDS else "series"
        labels, mask = classify(model, x, kind, evidence.get(name) if evidence else None)
        hit = labels == y
        result[name] = {"n":len(y), "raw":int(hit.sum()),
                        "correct":int((hit & mask).sum()), "wrong":int((~hit & mask).sum()),
                        "abstained":int((~mask).sum())}
        if name in ("noise","shuffled"):
            proba = p.probs(p.features(x,str(model["mode"])),p.restore(model))
            result[name]["score_only"] = int((proba.max(1)>=.8).sum())
        if name in KINDS:
            prior = y<3
            if previous is not None:
                result[name]["old_lost"] = int((prior & ~hit & (previous[name]==y)).sum())
            result[name].update(old_total=int(prior.sum()),old_raw=int((hit & prior).sum()),
                                old_correct=int((hit & mask & prior).sum()))
    return result


def batches(seed, n=150, stress=None, noise_seed=None, noise_n=None):
    out = {kind:p.generate(seed+i,n,kind) for i,kind in enumerate(KINDS)}
    x, y = p.generate(stress,500,"series") if stress else out["series"]
    rng = np.random.default_rng(stress+1 if stress else seed+10)
    noise = rng.standard_normal(x.shape)
    for level in (0,1,2,3,4):
        out[f"sd{level}"] = (x + level*noise,y)
    count = noise_n or len(y)
    out["noise"] = (np.random.default_rng(noise_seed or seed+11).normal(size=(count,8)),
                    np.full(count,-1))
    out["shuffled"] = (rng.permuted(x, axis=1), np.full(len(y),-1))
    return out


def passes(base, candidate):
    for k in KINDS:
        if candidate[k].get("old_lost",0) > 0:
            return False
        if any(candidate[k][field]<base[k][field] for field in ("correct","old_raw","old_correct")):
            return False
        if candidate[k]["wrong"] > base[k]["wrong"]:
            return False
    if candidate["noise"]["score_only"] > min(base["noise"]["score_only"], .09*base["noise"]["n"]):
        return False
    for k in ("noise","shuffled","sd0","sd1","sd2","sd3","sd4"):
        if candidate[k]["wrong"] > base[k]["wrong"]:
            return False
    return score(candidate) > score(base)


def score(rows):
    return sum(rows[k]["correct"] for k in ("sd2","sd3","sd4"))


def save(root,name,model):
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
        np.savez(f,**model)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,root/name)


def improve(root):
    root = Path(root)
    root.mkdir(exist_ok=True,parents=True)
    path = root/"signal.npz"
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            p.evaluate(Path(tmp))
            with np.load(Path(tmp)/"signal.npz",allow_pickle=False) as f:
                initial = dict(f)
    else:
        with np.load(path,allow_pickle=False) as f:
            initial = dict(f)
    validation = batches(57000, 750)
    previous = {k:classify(initial,validation[k][0],k)[0] for k in KINDS}
    base = metrics(initial,validation)
    best, chosen, top = base, initial, None
    cal = calibration()
    evidence = {k:support(cal,batch[0]) for k,batch in validation.items() if k not in ("image","audio")}
    x, y = p.generate(709,32,"series")
    rng = np.random.default_rng(4451)
    # Replay aligned signals from all three modalities during adaptation.
    replay = [x] + [x+rng.normal(0,sd,x.shape) for sd in (1,2,3,4)]
    for i, kind in enumerate(("image","audio")):
        replay.append(p.generate(712+i,32,kind)[0])
    train = np.vstack(replay)
    labels = np.tile(y,len(replay))
    trials = []
    for mode in ("diff","center"):
        for width in (4,8,16):
            weights = p.train(p.features(train,mode),labels,width,581+width)
            for temperature, gap, ratio in (
                (t,g,v) for t in (1.,1.2,1.4,1.6) for g in (8.,9.,10.) for v in (0.,1.)
            ):
                # Fold calibrated softmax temperature into the final linear layer.
                calibrated = (weights[0],weights[1]/temperature)
                model = dict(mode=mode, means=initial["means"], radii=initial["radii"],gap=gap,ratio=ratio,
                             **cal, **p.compress(calibrated,False))
                values = metrics(model,validation,evidence,previous)
                ok = passes(base,values)
                config = dict(mode=mode,width=width,gap=gap,ratio=ratio,temperature=temperature)
                trials.append(dict(**config,eligible=ok,score=score(values),
                                   score_only=values["noise"]["score_only"], shuffled_accepts=values["shuffled"]["wrong"]))
                if ok and score(values)>score(best):
                    best, chosen, top = values, model, config
    if top or not path.exists():
        if top:
            save(root,"previous.npz",initial)
        save(root,"signal.npz",chosen)
    return dict(selected=top,trials=trials,before=base,after=best)


def experiment(root):
    root = Path(root)
    if (root/"signal.npz").exists():
        raise ValueError("Use a fresh evaluation folder")
    p.evaluate(root)
    with np.load(root/"signal.npz",allow_pickle=False) as f:
        base = dict(f)
    report = improve(root)
    with np.load(root/"signal.npz",allow_pickle=False) as f:
        chosen = dict(f)
    for key, inputs in (("replay",batches(93208,100,310001,93217,400)),
                        ("fresh",batches(97812,500)), ("extra",batches(703021,500)),
                        ("final",batches(182645,500))):
        previous = {k:classify(base,inputs[k][0],k)[0] for k in KINDS}
        report[key] = {"before":metrics(base,inputs),"after":metrics(chosen,inputs,previous=previous)}
    return report

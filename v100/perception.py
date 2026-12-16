"""Numerical, spatial and acoustic observations share an eight-sample trajectory."""
import wave
from pathlib import Path
import numpy as np

CLASSES=("rising","falling","peak","valley")
MODES=("raw","center","diff")


def read_wav(path):
    with wave.open(str(path),"rb") as f:
        if (f.getsampwidth()!=2 or f.getnchannels()!=1 or f.getframerate()!=8000
            or not 2048<=f.getnframes()<=80000):
            raise ValueError("Expected 8 kHz mono PCM16, 0.256..10 seconds")
        return np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(float)/32768


def observe(x,kind):
    x=np.asarray(x,float)
    if not np.isfinite(x).all():raise ValueError("Nonfinite input")
    if kind=="image":
        if x.ndim!=2 or min(x.shape)<8 or (x<0).any():
            raise ValueError("Expected nonnegative grayscale image at least 8 by 8")
        # Bottom row is the origin. Each segment contains a bright trace.
        profile=np.array([part.mean(1) for part in np.array_split(x[::-1],8,axis=1)])
        profile-=profile.min(1,keepdims=True)
        if (profile.sum(1)<=1e-9).any():raise ValueError("Missing visual trace")
        x=profile@np.arange(len(x))/profile.sum(1)
    elif kind=="audio":
        if x.ndim!=1 or len(x)<2048:raise ValueError("Insufficient audio")
        frames=np.stack(np.array_split(x[:len(x)//8*8],8))
        spectrum=abs(np.fft.rfft(frames*np.hanning(frames.shape[1]),axis=1))
        spectrum[:,0]=0
        if np.min(spectrum.max(1))<1e-6:raise ValueError("Silence")
        x=spectrum.argmax(1)*(8000/frames.shape[1])
    elif kind!="series" or x.shape!=(8,):
        raise ValueError("Supply an eight-value series")
    if np.ptp(x)<1e-9:raise ValueError("Flat signal")
    return x


def generate(seed,count,kind):
    rng=np.random.default_rng(seed)
    data=[]
    for i in range(count):
        for label in range(4):
            t=np.linspace(0,1,8)
            peak=rng.uniform(.32,.68)
            triangle=np.minimum(t/peak,(1-t)/(1-peak))
            shape=(t,1-t,triangle,1-triangle)[label]
            x=shape*rng.uniform(9,19)+rng.uniform(4,9)+rng.normal(0,1.25,8)
            if kind=="image":
                frame=np.zeros((32,24))
                for j,k in enumerate(x):
                    frame[31-int(np.clip(round(k),0,31)),3*j:3*j+3]=1
                x=frame+rng.random(frame.shape)*.01
            elif kind=="audio":
                x=np.sin(2*np.pi*(150+x[:,None]*31)*np.arange(512)/8000).flatten()
                x+=rng.normal(0,.15,len(x))
            data.append((observe(x,kind),label))
    return np.stack([x for x,_ in data]),np.array([y for _,y in data])


def features(x,mode):
    if mode=="raw":return x/32
    y=x-x.mean(axis=1,keepdims=True)
    if mode=="diff":y=np.diff(y,axis=1)
    if mode=="diff":return y/(np.max(abs(y),axis=1,keepdims=True)+1e-6)
    return y/(y.std(axis=1,keepdims=True)+1e-6)


def train(x,y,width,seed):
    rng=np.random.default_rng(seed)
    a=rng.normal(0,.3,(x.shape[1],width))
    b=rng.normal(0,.3,(width,4))
    target=np.eye(4)[y]
    for _ in range(180):
        h=np.tanh(x@a)
        logits=h@b
        p=np.exp(logits-logits.max(axis=1,keepdims=True))
        d=(p/p.sum(1,keepdims=True)-target)/len(y)
        a-=.25*x.T@((d@b.T)*(1-h*h))
        b-=.25*h.T@d
    return a,b


def probs(x,params):
    a,b=params
    z=np.tanh(x@a)@b
    out=np.exp(z-z.max(1,keepdims=True))
    return out/out.sum(1,keepdims=True)


def compress(weights,sparse):
    state={}
    for i,p in enumerate(weights):
        scale=max(1e-8,float(np.max(abs(p)))/127)
        q=np.rint(p/scale).astype(np.int8)
        if sparse:q[abs(q)<np.percentile(abs(q),30)]=0
        state["q"+str(i)]=q
        state["scale"+str(i)]=np.float32(scale)
    return state


def restore(state):
    return tuple(state["q"+str(i)].astype(float)*state["scale"+str(i)] for i in (0,1))


def evaluate(root,seed=709,limit=24,test_seed=None):
    """Select on validation only. Measure prior classes again on the final split."""
    test_seed=seed+10 if test_seed is None else test_seed
    x,y=generate(seed,32,"series")
    val,labels=generate(seed+1,40,"series")
    old=y<3
    old_val=labels<3
    initial=train(features(x[old],"center"),y[old],6,seed)
    old_pred=probs(features(val,"center"),initial).argmax(1)
    floor=int((old_pred[old_val]==labels[old_val]).sum())
    baseline=int((old_pred==labels).sum())
    sweep=[]
    best=None
    # The previously unseen fourth class is added alongside replay of prior classes.
    for mode in MODES:
        for width in (3,6,12,24):
            if width>limit:continue
            weights=train(features(x,mode),y,width,seed)
            for sparse in (False,True):
                state=compress(weights,sparse)
                params=restore(state)
                distribution=probs(features(val,mode),params)
                predictions=distribution.argmax(1)
                min_coverage=min(float((distribution[labels==k].max(1)>=.8).mean()) for k in range(4))
                ok=predictions==labels
                total=int(ok.sum())
                kept=int(ok[old_val].sum())
                size=sum(p.size for p in params)
                valid=total>baseline and kept>=floor and min_coverage>=.75
                sweep.append(dict(mode=mode,width=width,pruned=sparse,correct=total,
                                  old=kept,eligible=valid,minimum_coverage=min_coverage))
                score=(total,kept,-size,sparse)
                if valid and (best is None or score>best[0]):
                    best=(score,mode,state,sweep[-1])
    if best is None:raise ValueError("No candidate passed the retention gate")
    _,mode,state,summary=best
    # Learn a class-specific support region using training examples only.
    scaled=features(x,"center")
    means=np.stack([scaled[y==i].mean(0) for i in range(4)])
    distance=np.linalg.norm(scaled-means[y],axis=1)
    radii=np.array([np.quantile(distance[y==i],.98) for i in range(4)])
    np.savez(root/"signal.npz",mode=mode,means=means,radii=radii,**state)
    params=restore(state)
    result={"test_seed":test_seed,"fit_seed":seed,"baseline_val":baseline,"retention_floor":floor,"selected":summary,
            "candidates":sweep,"tests":{},"few_shot":{}}
    for i,kind in enumerate(("series","image","audio")):
        test,gold=generate(test_seed+i,100,kind)
        pred=probs(features(test,mode),params)
        hits=pred.argmax(1)==gold
        covered=supported(test,pred,means,radii)
        prior=gold<3
        base=probs(features(test,"center"),initial).argmax(1)
        result["tests"][kind]=dict(total=len(test),correct=int(hits.sum()),
            old_before=int((base[prior]==gold[prior]).sum()),old_after=int(hits[prior].sum()),
            brier=float(np.mean(((pred-np.eye(4)[gold])**2).sum(1))),
            answered=int(covered.sum()),answered_correct=int(hits[covered].sum()))
        if kind=="series":
            for k in (1,3,5,10):
                scores=[]
                for j in range(10):
                    small,t=generate(seed+100+k*17+j,k,"series")
                    model=train(features(small,"center"),t,6,seed+j)
                    scores.append(float((probs(features(test,"center"),model).argmax(1)==gold).mean()))
                result["few_shot"][str(k)]=float(np.mean(scores))
    # Quantify false acceptance of inputs that have no supported label.
    noise=np.random.default_rng(test_seed+9).normal(size=(400,8))
    raw=probs(features(noise,mode),params)
    confidence=raw.max(1)
    result["unstructured_noise"]={"total":len(noise),"score_only":int((confidence>=.8).sum()),"false_accepts":int(supported(noise,raw,means,radii).sum())}
    return result


def supported(values,p,means,radii):
    classes=p.argmax(1)
    error=np.linalg.norm(features(values,"center")-means[classes],axis=1)
    return (p.max(1)>=.8)&(error<=radii[classes])


def classify(root,values,kind):
    x=observe(values,kind)
    with np.load(root/"signal.npz",allow_pickle=False) as saved:
        p=probs(features(x[None,:],str(saved["mode"])),restore(saved))[0]
        ok=supported(x[None,:],p[None,:],saved["means"],saved["radii"])[0]
    return {"label":CLASSES[int(p.argmax())] if ok else "unknown",
            "score":float(p.max()),"trajectory":x.tolist()}


def voice_vector(path):
    """Template matching on user-supplied isolated utterances, no transcription."""
    x=read_wav(path)
    x=x-x.mean()
    if x.std()<1e-5:raise ValueError("Silence")
    frames=np.lib.stride_tricks.sliding_window_view(x,256)[::80]
    power=abs(np.fft.rfft(frames*np.hanning(256),axis=1))[:,1:]**2
    bands=np.log1p(power.reshape(len(power),16,8).sum(2))
    bands=bands[bands.sum(1)>bands.sum(1).max()*.05]
    if len(bands)<8:raise ValueError("Utterance too short")
    v=np.stack([p.mean(0) for p in np.array_split(bands,8)]).ravel()
    return v/np.linalg.norm(v)

"""Fit additive continuous mechanisms with active interventions, then plan."""
import numpy as np


def experiments(measure, n):
    """All nodes observed. Identify total effects then recover direct coefficients."""
    base=np.asarray(measure({}),float)
    if base.shape!=(n,) or not np.isfinite(base).all() or not 1<=n<=32:
        raise ValueError("Invalid node count or sample")
    total=np.eye(n)
    for j in range(n):
        total[:,j]=np.asarray(measure({j:float(base[j]+1)}))-base
    direct=np.eye(n)-np.linalg.inv(total)
    direct[abs(direct)<1e-9]=0
    # Reject invalid models and cycles.
    todo=set(range(n))
    while todo:
        ready={k for k in todo if not any(direct[k,j] for j in todo)}
        if not ready:
            raise ValueError("Interventions inconsistent with an acyclic additive model")
        todo-=ready
    bias=base-direct@base
    for j in range(n):
        z={j:float(base[j]-1.5)}
        if not np.allclose(measure(z),simulate(direct,bias,z),rtol=1e-7,atol=1e-8):
            raise ValueError("Failed intervention check")
    return direct,bias


def simulate(direct,bias,forced):
    matrix=np.eye(len(bias))-direct
    rhs=bias.copy()
    for node,value in forced.items():
        if not 0<=node<len(bias) or not np.isfinite(value):
            raise ValueError("Invalid intervention")
        matrix[node]=0
        matrix[node,node]=1
        rhs[node]=value
    return np.linalg.solve(matrix,rhs)


def counterfactual(direct,factual,forced):
    # Hold the inferred exogenous contribution fixed across the two worlds.
    return simulate(direct,factual-direct@factual,forced)


def thermal_plan(start,target,transition,horizon=24):
    """Finite horizon dynamic programming. Temperature is discretized to half degrees."""
    if not 1<=horizon<=96:
        raise ValueError("Use a horizon of 1..96")
    states={start:(0,())}
    for _ in range(horizon):
        nxt={}
        for t,(energy,path) in states.items():
            for power in (0,1,2):
                y=transition(t,power)
                cost=(energy+power**2,path+(power,))
                if y not in nxt or cost<nxt[y]:
                    nxt[y]=cost
        if len(nxt)>10000:raise ValueError("State budget exceeded")
        states=nxt
    feasible=[(e,p,t) for t,(e,p) in states.items() if t>=target]
    if not feasible:return {"status":"unreachable"}
    e,p,t=min(feasible)
    return {"status":"planned","energy":e,"actions":p,"final":t}


def evaluate(seed=921,count=50):
    rng=np.random.default_rng(seed)
    correct=edges=0
    errors=[]
    for _ in range(count):
        n=6
        order=rng.permutation(n)
        truth=np.tril(rng.uniform(-1,1,(n,n))*(rng.random((n,n))<.4),-1)
        truth=truth[order][:,order]
        bg=rng.normal(size=n)
        def oracle(z,background=bg,order=order,truth=truth):
            y=background.copy()
            for k in np.argsort(order):
                y[k]=z[k] if k in z else y[k]+truth[k]@y
            return y
        A,b=experiments(oracle,n)
        edges+=int(np.array_equal(A!=0,truth!=0))
        for _ in range(10):
            z={int(k):rng.uniform(-5,5) for k in rng.choice(n,2,replace=False)}
            different=rng.normal(size=n)
            pred=counterfactual(A,oracle({},different),z)
            err=float(np.max(abs(pred-oracle(z,different))))
            errors.append(err)
            correct+=int(err<1e-7)
    def simulator(t,p):
        return round(2*(.875*t+1.25+1.5*p))/2
    X=np.array([[t,p,1] for t in range(8,32,4) for p in range(3)])
    coeff=np.linalg.lstsq(X,[simulator(t,p) for t,p,_ in X],rcond=None)[0]
    plan=thermal_plan(12,22,lambda t,p:round(round(2*float([t,p,1]@coeff),8))/2)
    t=12
    for p in plan["actions"]:t=simulator(t,p)
    plan["replayed"]=t
    return dict(worlds=count,edge_sets=edges,correct=correct,total=len(errors),max_error=max(errors),plan=plan)

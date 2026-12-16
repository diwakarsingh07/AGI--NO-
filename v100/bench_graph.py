"""One million single-premise links, time traversal separately from construction."""
import json
import time
from pathlib import Path
import tempfile
import numpy as np
from .memory import compile_graph, store, CSR


def bench(n=1_000_000):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        compile_graph(root)
        seq=np.arange(n+1,dtype=np.uint32)
        store(root,(np.append(seq,np.uint32(n)),seq[:-1],seq[1:],np.ones(n,np.uint32)))
        graph=CSR(root)
        times=[]
        for _ in range(5):
            start=time.perf_counter()
            seen=graph.run([0])
            times.append(round(1000*(time.perf_counter()-start),3))
            assert int(seen[-1])==n and np.count_nonzero(seen)==n+1
        return dict(chain_edges=n,array_bytes=sum(a.nbytes for a in graph.arr),traversal_ms=times)

if __name__=="__main__":
    print(json.dumps(bench()))

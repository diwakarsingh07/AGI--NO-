"""Pinned training splits. Token counts are decoder INPUT lengths including BOS."""
from pathlib import Path
import json, gzip, math
from neural.combo_data import RemoteFile, transform, store, key

SOURCES = json.loads(Path(__file__).with_name('manifest.json').read_text())
LM = {'tiny', 'cosmo', 'edu', 'finemath'}
MIX = dict(tiny=20, edu=15, cosmo=10, gsm=20, ropes=10, squad=5,
           arc_easy=5, talk=5, relation=10)

def fetch(name, count, root):
    import pyarrow.parquet as pq
    cfg = SOURCES[name]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}-{cfg['sha']}-{count}.json.gz"
    if path.exists():
        with gzip.open(path, 'rt') as fh:
            return json.load(fh)
    rows = []
    print('Downloading', name, count, flush=True)
    for part in cfg['paths']:
        url = f"https://huggingface.co/datasets/{cfg['repo']}/resolve/{cfg['sha']}/{part}"
        with RemoteFile(url) as reader:
            for block in pq.ParquetFile(reader).iter_batches(512, columns=cfg['columns'], use_threads=False):
                rows.extend(block.slice(0, count-len(rows)).to_pylist())
                if len(rows) == count:
                    store(path, rows)
                    return rows
    raise ValueError(f'{name} has only {len(rows)} rows')

def format_row(k, r):
    if k in LM:
        return '', r['text']
    if k == 'gsm':
        return transform('math', r)
    if k in ('arc_easy', 'openbook'):
        c = r['choices']
        opts = dict(zip(c['label'], c['text'], strict=True))
        q = r['question'] if k == 'arc_easy' else r['fact1']+'\n'+r['question_stem']
        return q+'\nOptions: '+' | '.join(opts.values()), opts[r['answerKey']]
    if k in ('ropes', 'squad'):
        context = r['context'] if k == 'squad' else r['background']+'\n'+r['situation']
        return context+'\n'+r['question'], r['answers']['text'][0]
    if k == 'boolq':
        return r['passage']+'\n'+r['question'], 'YES' if r['answer'] else 'NO'
    if k == 'sciq':
        return r['support']+'\n'+r['question'], r['correct_answer']
    if k == 'talk':
        history = []
        for msg in r['messages']:
            if msg['role'] == 'assistant':
                if history:
                    return '\n'.join(history), msg['content']
                break
            history.append(msg['role']+': '+msg['content'])
        return None
    raise KeyError(k)

def group(r, q, a):
    return key(r.get('background') or r.get('context') or r.get('passage') or q or a)

def audit(tok, read, n=512):
    def stats(values):
        v = sorted(values)
        return dict(n=len(v), median=v[(len(v)-1)//2], p90=v[math.ceil(.9*len(v))-1],
                    maximum=max(v), fit={i: sum(z<=i for z in v) for i in (192,512,1024,2048)})
    result = {}
    for k in SOURCES:
        rows = read(k, 7473 if k == 'gsm' else n)
        sizes, full, old = [], [], []
        for r in rows:
            pair = format_row(k, r)
            if not pair: continue
            q, a = pair
            target = tok.encode(a)
            sizes.append(1+len(tok.encode(q+'\n') if q else [])+len(target))
            if k == 'gsm':
                full.append(len(target))
                old.append(len(tok.encode(transform('math', r, final_only=True)[1])))
                assert tok.decode(target) == r['answer']
        result[k] = dict(rows=len(rows), **stats(sizes))
        if k == 'gsm':
            result[k].update(worked_target_tokens=sum(full), final_only_tokens=sum(old))
    return result

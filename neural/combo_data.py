"""Reproducible data mixtures for the existing JARVIS decoder."""
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time

SEED = 307
SOURCES = {
    "story": ("roneneldan/TinyStories", "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
              "data/train-00000-of-00004-2d5a1467fff1081b.parquet"),
    "education": ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f",
                  "cosmopedia-v2/train-00000-of-00104.parquet"),
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
             "main/{split}-00000-of-00001.parquet"),
    "science": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
                "ARC-Challenge/{split}-00000-of-00001.parquet"),
}
PARTS = ("train", "validation", "test")


class RemoteFile(io.RawIOBase):
    """Read bounded ranges from one immutable public Parquet shard."""
    def __init__(self, url):
        import requests
        self.session = requests.Session()
        self.url = url
        self.pos = 0
        self.size = None
        self.start = 0
        self.chunk = b""
        self.tail = self.fetch("-65536")

    def fetch(self, span):
        for attempt in range(3):
            try:
                headers = {"Range": "bytes="+span, "Accept-Encoding": "identity"}
                with self.session.get(self.url, headers=headers, stream=True, timeout=(20,90)) as r:
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range",""))
                    if r.status_code != 206 or not m:
                        raise IOError(f"Public shard did not serve range {span} (HTTP {r.status_code})")
                    a,b,size = map(int, m.groups())
                    expected = (max(0,size-int(span[1:])) if span.startswith("-")
                                else int(span.split("-")[0]))
                    end = size-1 if span.startswith("-") else min(size-1,int(span.split("-")[1]))
                    if (a,b)!=(expected,end) or self.size not in (None,size):
                        raise IOError("Unexpected range from data host")
                    self.size = size
                    data = r.content
                    if len(data) != b-a+1:
                        raise IOError("Truncated range")
                    return data
            except OSError:
                if attempt == 2:
                    raise
                print("Retrying public shard",flush=True)
                time.sleep(2**attempt)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        loc = (0,self.pos,self.size)[whence] + offset
        if loc < 0:
            raise ValueError("Negative file position")
        self.pos = loc
        return loc

    def read(self, n=-1):
        n = self.size-self.pos if n<0 else min(n,self.size-self.pos)
        if n <= 0:
            return b""
        if self.pos>=self.size-len(self.tail):
            start = self.size-len(self.tail)
            data = self.tail
        else:
            if not self.start <= self.pos <= self.start+len(self.chunk)-n:
                end = min(self.pos+max(n, 8<<20),self.size)-1
                self.chunk = self.fetch(f"{self.pos}-{end}")
                self.start = self.pos
            start, data = self.start, self.chunk
        i = self.pos-start
        self.pos += n
        return data[i:i+n]

    def close(self):
        self.session.close()
        super().close()


def stream(kind, split):
    import pyarrow.parquet as pq
    repo, sha, filename = SOURCES[kind]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{sha}/"+filename.format(split=split)
    with RemoteFile(url) as reader:
        table = pq.ParquetFile(reader)
        columns = ["text"] if kind in ("story","education") else None
        for batch in table.iter_batches(batch_size=256, columns=columns, use_threads=False):
            yield from batch.to_pylist()


def canonical(text):
    return " ".join(text.split()).casefold()


def key(text):
    return hashlib.sha256(canonical(text).encode()).hexdigest()


MATH_INSTRUCTION = "Show the calculation and end with #### followed by the number. "


def worked_math(row):
    question, answer = row["question"].strip(), row["answer"]
    steps, marker, final = answer.rpartition("####")
    if not (question and marker and steps.strip() and final.strip()):
        return None
    return MATH_INSTRUCTION + question, answer


def transform(kind, row, *, final_only=False):
    if kind in ("story","education"):
        # Preserve punctuation, paragraph breaks and a range of topic lengths.
        body = row["text"].strip()[:4500]
        return ("",body) if len(body)>=180 else None
    if kind=="math":
        if not final_only:
            return worked_math(row)
        if "####" not in row["answer"]:
            return None
        target = row["answer"].rsplit("####",1)[1].strip().replace(",","")
        return "Give the number only. "+row["question"].strip(),target
    labels = row["choices"]["label"]
    if len(labels)!=4 or row["answerKey"] not in labels:
        return None
    choices = " ".join(f"{k}) {v}" for k,v in zip("ABCD",row["choices"]["text"],strict=True))
    return "Choose a letter. "+row["question"].strip()+" "+choices, "ABCD"[labels.index(row["answerKey"])]


def public_rows(kind, train_count, held, reader=stream, *, final_only=False):
    splits = ("train","train","train")
    if kind=="science":
        splits = PARTS
    elif kind=="math":
        splits = ("train","train","test")
    seen = set()
    data = {}
    prev = None
    for part,split,n in zip(PARTS,splits,(train_count,held,held)):
        if split!=prev:
            rows = iter(reader(kind,split))
            prev = split
        data[part] = []
        for raw in rows:
            pair = transform(kind,raw,final_only=final_only)
            if not pair:
                continue
            p,a = pair
            mark = key(p or a)
            if not a or mark in seen:
                continue
            seen.add(mark)
            data[part].append([p,a])
            if len(data[part])==n:
                break
            if len(data[part])%2500 == 0:
                print(kind,part,len(data[part]),"/",n,flush=True)
        if len(data[part])!=n:
            raise ValueError(f"{kind} {part} only yielded {len(data[part])} usable rows")
        print(kind,part,n,flush=True)
    return data


def store(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        with gzip.GzipFile(fileobj=f,mode="wb",compresslevel=3,mtime=0,filename="") as gz:
            gz.write(json.dumps(data,ensure_ascii=False,separators=(",",":")).encode())
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def public_cache(root, profile, *, final_only=False):
    from concurrent.futures import ThreadPoolExecutor
    counts = {"check":(24,24,24,24),"pilot":(12000,5000,5000,900),
              "long":(80000,24000,7000,1000)}[profile]
    held = 8 if profile=="check" else 128
    def fetch(item):
        kind, n = item
        path = root/(f"math_worked_{profile}.json.gz" if kind=="math" and not final_only else f"{kind}.json.gz")
        if not path.exists():
            print("Streaming",kind,flush=True)
            store(path,public_rows(kind,n,held,final_only=final_only))
        with gzip.open(path,"rt") as f:
            return kind,json.load(f)
    with ThreadPoolExecutor(max_workers=3) as workers:
        return dict(workers.map(fetch,zip(SOURCES,counts)))

"""Local question learning and source retrieval. No generated answer is a fact."""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

STARTER = json.loads(Path(__file__).with_name("lexicon.json").read_text())
BLOCK = re.compile(r"\b(not|no|never|without|unless|if|except|maybe|previously|formerly|"
                   r"nahi|nhi|might|either|or|and|but|before|after|instead|isn't|didn't)\b", re.I)
STOP = set("is are was for on what a the name which to in at where does who did of tell me please "
           "can you could find give about hai ka ki kis mein it would do show want s exactly ko kaun se".split())


def normalize(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 512:
        raise ValueError("Expected 1..512 characters")
    return " ".join(text.replace("’", "'").split()).rstrip("?.!")


def words(s):
    def stem(w):
        if len(w)>5 and w.endswith("ed"):
            return w[:-1]
        if len(w)>4 and w.endswith("ies"):
            return w[:-3]+"y"
        if len(w)>5 and w.endswith("ing"):
            return w[:-3]
        if len(w)>4 and w.endswith("s") and not w.endswith(("ss","us")):
            return w[:-1]
        return w
    return [stem(w) for w in re.findall(r"[\w-]+", s.casefold())]


def read_fact(text, lexicon):
    text = normalize(text)
    if BLOCK.search(text) or re.search(r"[!?;:]", text):
        return None
    found = set()
    for role, item in lexicon.items():
        for frame in item.get("facts", ()):
            pattern = re.escape(frame)
            for key in ("a", "b"):
                pattern = pattern.replace(re.escape("{"+key+"}"), rf"(?P<{key}>[\w'-]+(?: [\w'-]+){{0,5}})")
            m = re.fullmatch(pattern, text, re.I)
            if m:
                found.add((m["a"], role, m["b"]))
    return found.pop() if len(found) == 1 else None


def features(text):
    tokens = words(text)
    content = [x for x in tokens if x not in STOP]
    weights = Counter()
    for x in tokens:
        weights["w:"+x] += .23 if x in STOP else 1.
    for a, b in zip(tokens, tokens[1:]):
        weights["p:"+a+" "+b] += .35
    for w in content:
        for j in range(len(w)-2):
            weights["g:"+w[j:j+3]] += .36
    return weights


def similarity(a, b):
    return sum(a[k]*v for k, v in b.items() if k in a)


class Reader:
    """Regularized kernel classifier, refitted from demonstrations at each revision."""
    def __init__(self, lessons):
        rows = {}
        for frame, path in lessons:
            key = normalize(frame).casefold().replace("{a}", " ")
            if key in rows and rows[key] != tuple(path):
                raise ValueError("Conflicting language demonstrations")
            rows[key] = tuple(path)
        if len(rows) > 384:
            raise ValueError("Maximum 384 distinct demonstrations")
        self.labels = sorted(set(rows.values()))
        self.docs = [features(x) for x in rows]
        self.freq = Counter(k for doc in self.docs for k in doc)
        self.docs = [self.vector(doc) for doc in self.docs]
        gram = np.array([[similarity(x, y) for y in self.docs] for x in self.docs])
        Y = np.eye(len(self.labels))[[self.labels.index(v) for v in rows.values()]]
        self.alpha = np.linalg.solve(gram + .16*np.eye(len(rows)), Y)

    def vector(self, raw):
        v = {k: val*(1+math.log((1+len(self.docs))/(1+self.freq[k]))) for k,val in raw.items()}
        norm = math.sqrt(sum(x*x for x in v.values())) or 1.
        return {k: val/norm for k,val in v.items()}

    @staticmethod
    def split(question, names):
        s = normalize(question).casefold()
        if BLOCK.search(s) or re.search(r"[;?!]", s):
            return None
        spans = []
        for name in names:
            for m in re.finditer(r"(?<!\w)"+re.escape(name)+r"(?!\w)", s):
                spans.append((m.start(), m.end(), name))
        # Exclude a shorter name contained in a longer one. Reject multi-entity questions.
        spans = [(a,b,n) for a,b,n in spans if not any(c<=a and b<=d and d-c>b-a for c,d,_ in spans)]
        if len(spans) != 1:
            return None
        a,b,name = spans[0]
        return name, s[:a]+"{a}"+s[b:]

    def parse(self, question, names):
        split = self.split(question, names)
        if not split:
            return None
        name, frame = split
        prompt = frame.replace("{a}", " ")
        query = self.vector(features(prompt))
        sim = np.array([similarity(v, query) for v in self.docs])
        scores = sim @ self.alpha
        best, second = np.argsort(scores)[-2:][::-1]
        # Reject qualifiers and topics that the teaching data never covered.
        content = [w for w in words(prompt) if w not in STOP]
        familiar = sum("w:"+w in self.freq for w in content)
        if (not familiar or familiar != len(content) or sim.max() < .42 or
                scores[best] < .33 or scores[best]-scores[second] < .16):
            return None
        return name, self.labels[best], round(float(scores[best]), 4)


class Passages:
    """BM25 fallback on verbatim sentences. Does not issue a fact verdict."""
    def __init__(self, notes):
        self.docs = [(source, s, Counter(words(s))) for source, text in notes
                     for s in re.split(r"(?<=[.!?])\s+|\n+",text.strip()) if s.strip()]
        self.freq = Counter(k for _,_,doc in self.docs for k in doc)
        self.mean = sum(sum(d.values()) for _,_,d in self.docs)/max(1,len(self.docs)) or 1

    def retrieve(self, question):
        hits = []
        for source, s, doc in self.docs:
            score = 0.
            for term in set(words(question))-STOP:
                if term in doc:
                    idf = math.log((len(self.docs)+1)/(self.freq[term]+.5))
                    score += idf*doc[term]*2.2/(doc[term]+1.2*(.25+.75*sum(doc.values())/self.mean))
            if score:
                hits.append(dict(source=source, excerpt=s[:750], score=round(score, 3)))
        return sorted(hits,key=lambda x:-x["score"])[:3]

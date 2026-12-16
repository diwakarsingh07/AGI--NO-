"""Discover functional relation compositions and check their premises using V100."""
from collections import defaultdict, Counter
from v100.memory import Memory


class Graph:
    def __init__(self, root, facts):
        self.edges = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
        self.names = {}
        self.by_relation = defaultdict(set)
        for a, r, b, source in facts:
            for value in (a, b):
                self.names.setdefault(value.casefold(), value)
            a, b = a.casefold(), b.casefold()
            self.edges[a][r][b].add(source)
            self.by_relation[r].add(a)
        self.conflicts = [(a, r) for a, relations in self.edges.items()
                          for r, values in relations.items() if len(values) > 1]
        self.rules = {}
        self.gaps = {}
        self._paths = {}
        self._discover()
        # Inferred claims never enter the next induction's observations.
        self.memory = Memory(root)
        self.tokens = {}
        self.givens = []
        self.proposals = defaultdict(list)
        events = []
        for a, rels in self.edges.items():
            for r, values in rels.items():
                if len(values) == 1:
                    self.givens.append(self.token(a, r, next(iter(values))))
        for target, rule in self.rules.items():
            for a in self.by_relation[rule["path"][0]]:
                path = self.paths(a).get(tuple(rule["path"]))
                if not path or target in self.edges[a]:
                    continue
                b = path[-1][2]
                self.proposals[a, target].append((b, path))
                events.append(dict(op="rule", needs=[self.token(*p) for p in path],
                                   head=self.token(a, target, b), source=target))
        # Disposable CSR cache. The revisioned source file owns all durable state.
        self.memory.events = events

    def token(self, a, r, b):
        return self.tokens.setdefault((a, r, b), str(len(self.tokens)))

    def paths(self, start):
        if start in self._paths:
            return self._paths[start]
        found = {}
        stack = [(start, (), [], {start})]
        while stack:
            a, keys, proof, seen = stack.pop()
            for r, values in self.edges.get(a, {}).items():
                if len(values) != 1:
                    continue
                b = next(iter(values))
                if b in seen:
                    continue
                key = keys + (r,)
                found[key] = proof + [(a, r, b)]
                if len(found) > 256:
                    raise ValueError("Too many paths per entity")
                if len(key) < 3:
                    stack.append((b, key, found[key], seen | {b}))
        self._paths[start] = found
        return found

    def _discover(self):
        """Find X -> R -> Z explained by X -> P -> Y -> Q -> Z, etc."""
        counts = Counter()
        for a in self.edges:
            counts.update(k for k in self.paths(a) if len(k) > 1)
        self.motifs = [(list(k), n) for k, n in counts.most_common(30) if n >= 3]
        for target, starts in self.by_relation.items():
            if len(starts) < 4 or any(len(self.edges[a][target]) != 1 for a in starts):
                continue
            # Freeze hypotheses on three training roots. Require a separate check root.
            order = sorted(starts)
            support = {}
            for a in order:
                b = next(iter(self.edges[a][target]))
                support[a] = {k for k, p in self.paths(a).items()
                              if len(k) > 1 and target not in k and p[-1][2] == b}
            viable = set.intersection(*(support[a] for a in order[:3]))
            checked = {k for k in viable if all(k in support[a] for a in order[3:])}
            if len(checked) == 1:
                self.rules[target] = dict(path=list(next(iter(checked))), examples=order[:3],
                                          checks=order[3:])
            elif len(checked) > 1:
                for a in sorted(set(self.edges)-starts):
                    paths = self.paths(a)
                    values = {paths[k][-1][2] for k in checked if k in paths}
                    if len(values) > 1:
                        self.gaps[target] = dict(subject=self.names[a],
                                                 alternatives=sorted(self.names[v] for v in values))
                        break

    def evidence(self, path):
        return [dict(subject=self.names[a], relation=r, value=self.names[b],
                     sources=sorted(self.edges[a][r][b])) for a, r, b in path]

    def follow(self, subject, route):
        a = subject.casefold()
        proof, hypotheses = [], []
        for r in route:
            values = self.edges.get(a, {}).get(r, {})
            if len(values) > 1:
                return dict(status="conflict", proof=self.evidence([(a, r, b) for b in values]))
            if values:
                b = next(iter(values))
                proof += self.evidence([(a, r, b)])
            elif (a, r) in self.proposals:
                b, path = self.proposals[a, r][0]
                result = self.memory.infer(self.givens, self.token(a, r, b))
                if result["status"] != "derived":
                    return dict(status="unknown", reason="missing premise")
                proof += self.evidence(path)
                hypotheses.append(dict(target=r, **self.rules[r]))
            else:
                return dict(status="unknown", reason="missing fact", subject=self.names.get(a, a),
                            relation=r, proof=proof)
            a = b
        return dict(status="predicted" if hypotheses else "supported",
                    answer=self.names[a], proof=proof, hypotheses=hypotheses)

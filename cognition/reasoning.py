"""Bounded symbolic execution with an independent answer check."""
from collections import deque, defaultdict
from cognition.semantic import parse
from learning.verification import verify_order, verify_ratio
from memory.graph_bridge import link


def chain(edges, start, goal):
    adjacency = defaultdict(list)
    for a,b in edges:
        adjacency[a].append(b)
    parents = {start:None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parents[node]
            return path[::-1]
        for other in adjacency[node]:
            if other not in parents:
                parents[other] = node
                queue.append(other)
    return []


def order(problem):
    edges = problem["facts"]
    a,b = problem["goal"]
    if len(edges) > 128:
        raise ValueError("At most 128 ordering relations")
    path = chain(edges,a,b)
    if any(chain(edges,y,x) for x,y in edges):
        answer = "CONTRADICTION"
        path = []
    elif a == b:
        answer = "NO"
    elif path:
        answer = "YES"
    else:
        path = chain(edges,b,a)
        answer = "NO" if path else "UNKNOWN"
    if verify_order(edges,a,b) != answer:
        raise ValueError("Ordering verifier disagreed")
    return answer, path


def ratio(problem):
    a,b,c,d = problem["coefficients"]
    if not (c or d) or (c and (-d)%c == 0 and (-d)//c >= 1):
        raise ValueError("Sum ratio undefined at a positive integer")
    result = [(2*a,b-a),(2*c,d-c)]
    if not verify_ratio((a,b,c,d), result):
        raise ValueError("Difference check failed")
    def show(pair):
        return f"({pair[0]}n{pair[1]:+d})"
    return ":".join(map(show,result)), ["S(2n-1) = (2n-1) times term n",
                                         "Cancel the common factor where the ratio exists"]


def solve(graph, prompt, checkpoint=None):
    problem = parse(prompt)
    if problem["task"] == "ap":
        answer, proof = ratio(problem)
        rule = "AP sum ratio at 2n-1 gives the nth term ratio"
    else:
        answer, proof = order(problem)
        rule = "Strict ordering before is transitive and irreflexive. Check full constraints."
    source = "checked-task-v1"
    fact = graph.node("variable", prompt, source)
    axiom, bid, goal = link(graph, rule, [fact], f"{prompt} => {answer}", source)
    trace = graph.retrieve_path(rule, [fact], [axiom], goal)
    result = dict(answer=answer, proof=proof, trace=trace, verified=True)
    if checkpoint:
        from neural.trainer import generate
        proposal = generate(checkpoint,prompt)
        result.update(proposal=proposal, matched=proposal.strip() == answer)
        graph.remember(prompt, answer, expected=proposal, source=source, verified=True)
    return result

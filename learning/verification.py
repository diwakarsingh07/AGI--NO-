"""Independent checks for restricted mathematical domains."""
from fractions import Fraction
from graphlib import TopologicalSorter, CycleError


def verify_order(edges, a, b):
    def consistent(extra):
        graph = TopologicalSorter()
        for left, right in [*edges, *extra]:
            graph.add(right, left)
        try:
            tuple(graph.static_order())
            return True
        except CycleError:
            return False
    if not consistent([]):
        return "CONTRADICTION"
    if a == b or not consistent([(a,b)]):
        return "NO"
    return "UNKNOWN" if consistent([(b,a)]) else "YES"


def verify_ratio(coefficients, proposed):
    # Both term expressions are linear. Two distinct points prove equality.
    for (a,b), (slope,offset) in zip(zip(coefficients[::2], coefficients[1::2]), proposed, strict=True):
        for n in (1,2):
            difference = n*(a*n+b) - (n-1)*(a*(n-1)+b)
            if slope*n+offset != difference:
                return False
    return True


def verify_examples(rule, training, checks):
    seen = {x for x,_ in training}
    if len({x for x,_ in checks}) < 2 or any(x in seen for x,_ in checks):
        raise ValueError("Supply two distinct held-out inputs")
    slope, offset = rule
    return all(Fraction(y)-offset == slope*x for x,y in checks)

"""Induce an affine rule from exact integer demonstrations."""
from fractions import Fraction


def affine(samples):
    points = sorted(set(samples))
    if len({x for x, _ in points}) < 3:
        raise ValueError("Need three different inputs")
    x0, y0 = points[0]
    x1, y1 = points[-1]
    slope = Fraction(y1-y0, x1-x0)
    offset = y0 - slope*x0
    if any(slope*x + offset != y for x,y in points):
        raise ValueError("Examples contradict an affine rule")
    return slope, offset

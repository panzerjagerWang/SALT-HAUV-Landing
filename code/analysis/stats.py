"""Small statistics helpers for the result tables: Wilson intervals, exact McNemar tests, Holm correction."""
import json
import math
from pathlib import Path

from scipy.stats import binomtest


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),)*3
    p = k/n
    centre = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return p, centre - half, centre + half


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired booleans. Returns (a only, b only, p)."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    p = 1. if n == 0 else binomtest(only_a, n, .5).pvalue
    return only_a, only_b, p


def holm(pvalues):
    """Holm-adjusted p-values in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.]*len(pvalues), 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(pvalues) - rank)*pvalues[i]))
        adjusted[i] = running
    return adjusted


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip().startswith("{")]


def paired(rows_a, rows_b, key="strict"):
    """Outcomes of two methods on the scenarios that both flew."""
    index = {(r["seed"], r["level"]): r for r in rows_b}
    a, b = [], []
    for r in rows_a:
        other = index.get((r["seed"], r["level"]))
        if other is not None:
            a.append(bool(r[key]))
            b.append(bool(other[key]))
    return a, b

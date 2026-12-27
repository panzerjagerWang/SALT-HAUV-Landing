"""Holm adjustment for the checks of build.py (same rule as code/analysis/stats.py)."""


def holm_list(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.]*len(pvalues), 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(pvalues) - rank)*pvalues[i]))
        adjusted[i] = running
    return adjusted

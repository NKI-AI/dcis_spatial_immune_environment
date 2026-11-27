"""Non-parametric effect size utilities."""

import numpy as np
from scipy.stats import kruskal, mannwhitneyu


def _kw_row(variable: str, stratification: str, groups: list[np.ndarray]) -> dict | None:
    n = sum(len(g) for g in groups)
    k = len(groups)
    if k < 2 or n < 3:
        return None
    H, p = kruskal(*groups)
    eta2 = max(0.0, (H - k + 1) / (n - k))
    r_rb: float | None = None
    if k == 2 and len(groups[0]) > 0 and len(groups[1]) > 0:
        U, _ = mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        r_rb = 1 - 2 * U / (len(groups[0]) * len(groups[1]))
    return {
        "Variable": variable.replace("\n", " "),
        "Stratification": stratification.replace("\n", " "),
        "n": n,
        "H": round(H, 3),
        "p": f"{p:.4f}",
        "η²": round(eta2, 3),
        "r_rb": f"{r_rb:.3f}" if r_rb is not None else "—",
    }

import math


def beta_series(x, a, b):
    term = 1 / a
    total = term
    for n in range(1, 256):
        term *= x * (n - b) * (a + n - 1) / (n * (a + n))
        total += term
        if abs(term) < abs(total) * 1e-17:
            return total * x**a * math.gamma(a + b) / (math.gamma(a) * math.gamma(b))
    raise ArithmeticError("incomplete beta failed to converge")


def p_value(ci):
    if ci["se"] == 0:
        return float(ci["mean"] == 0)
    t = ci["mean"] / ci["se"]
    x = 19 / (19 + t * t)
    if x <= 0.5:
        return beta_series(x, 9.5, 0.5)
    return 1 - beta_series(1 - x, 0.5, 9.5)


def holm(rows):
    if len(rows) != 336 or len({(r["task"], r["comparison"], r["measure"]) for r in rows}) != 336:
        raise ValueError("Holm requires the complete six-comparison family")
    counts = dict(above=0, below=0)
    for remaining, row in zip(range(336, 0, -1), sorted(rows, key=lambda x: x["p"])):
        if row["p"] > 0.05 / remaining:
            break
        counts["above" if row["mean"] > 0 else "below"] += 1
    return counts

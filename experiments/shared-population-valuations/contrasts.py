import math
from statistics import mean

from protocols import ARMS, CONFIG, GOAL, SHARED, VALUES, require
from analysis import interval, signed_prediction, sign, verdict
from multiplicity import at_least, p_value

S, G, O, V, Q = VALUES
TABLE = ("archive", "q_learning_0.05")
LIST = ("archive", "acs_svl")


def contrasts(task):
    cap = CONFIG[task]["cap"]
    for arm in ARMS:
        s, g, o, v, q = [(arm, x) for x in VALUES]
        for i, (left, right) in enumerate([(g, s), (o, g), (q, o), (v, q), (TABLE, q)], 1):
            yield i, arm, cap, left, right
    shared, goal = (SHARED, S), (GOAL, G)
    for i, (left, right) in enumerate([(goal, shared), (goal, TABLE), (goal, LIST), (LIST, shared)], 6):
        yield i, "agents", 100, left, right


def differences(task, group, scores):
    require(CONFIG[task]["group"] == group, "aliasing group")
    result = {}
    for i, arm, cap, left, right in contrasts(task):
        a, b = [scores[(cap,) + key] for key in (left, right)]
        require(all(0 <= v <= 1 + 1e-12 for v in (a, b)), "invalid score")
        result[arm, i] = a - b
    check_sum(task, scores, result)
    return result


def check_sum(task, scores, result):
    cap = CONFIG[task]["cap"]
    gap = scores[(cap,) + TABLE] - scores[cap, GOAL, G]
    require(abs(sum(result[GOAL, i] for i in (2, 3, 5)) - gap) <= 1e-12, "decomposition")


def summarize(xs):
    require(len(xs) == 20 and all(math.isfinite(x) for x in xs), "paired values")
    ci = interval(xs)
    return dict(**ci, raw_mean=mean(xs), sign=sign(ci), p=p_value(ci))


def zero_variance(rows):
    return [dict(row) for row in rows if row["se"] == 0]


def holm(rows):
    expected = {(t, arm, i, m) for t in CONFIG for i, arm, *_ in contrasts(t) for m in ("primary", "final")}
    require(
        len(rows) == len(expected) == 784
        and expected == {(x["task"], x["arm"], x["comparison"], x["measure"]) for x in rows},
        "family",
    )

    def probability(x):
        return p_value(x) if x["se"] == 0 else x["p"]

    counts = dict(above=0, below=0)
    for remaining, x in zip(range(len(rows), 0, -1), sorted(rows, key=probability)):
        if probability(x) > 0.05 / remaining:
            break
        counts["above" if x["mean"] > 0 else "below"] += 1
    return counts


def group_verdict(rows):
    signs = [
        x["sign"]
        for x in rows
        if not (
            x["measure"] == "final" and at_least(x["left_mean"], 0.99) and at_least(x["right_mean"], 0.99)
        )
    ]
    return verdict(signs.count(1), signs.count(-1), len(signs))


def p5(task, shared, separate):
    require(len(shared) == len(separate) == 20, "P5 pairing")
    delta = summarize([a - b for a, b in zip(separate, shared)])
    if task == "mazema":
        prediction = signed_prediction(delta, 1)
    elif CONFIG[task]["group"] == "no_aliasing":
        prediction = "supported" if at_least(mean(shared), 0.95) else "contradicted"
    else:
        prediction = ""
    return dict(
        shared=mean(shared),
        observation_goal=mean(separate),
        difference=delta["raw_mean"],
        low=delta["low"],
        high=delta["high"],
        judgment=prediction,
    )

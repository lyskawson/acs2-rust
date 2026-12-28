from collections import defaultdict
from statistics import mean

from protocols import ARMS, CONFIG, GOAL, SEEDS, VALUES, require
from analysis import GROUPS, MEASURES, signed_prediction
from contrasts import O, contrasts, differences, group_verdict, holm, summarize, zero_variance
from control import metadata
from multiplicity import at_least

FULL, TRAIN = "all", "trainable"


def parts(statuses):
    require(statuses and set(statuses) <= {"supported", "contradicted", "inconclusive"}, "prediction parts")
    if "contradicted" in statuses:
        return "contradicted"
    return "supported" if set(statuses) == {"supported"} else "inconclusive"


def direction(verdict, target):
    if verdict == target:
        return "supported"
    return "contradicted" if verdict in ("improves", "worsens") else "inconclusive"


def decomposition(components):
    a, b, c = (components[i] for i in (2, 3, 5))
    diff = summarize([x - y for x, y in zip(a, b)])
    first = summarize(a)
    judgments = [signed_prediction(x, 1) for x in (first, diff)]
    means = [mean(v) for v in (a, b, c)]
    total = sum(means)
    reading = "withheld"
    if total > 0 and parts(judgments) == "supported" and means[0] > total / 2:
        reading = "cell sharing"
    elif total > 0 and diff["sign"] < 0 and means[1] > total / 2:
        reading = "quality weights and rule turnover"
    return (
        first,
        diff,
        dict(
            **{f"mean_{i}": x for i, x in zip((2, 3, 5), means)},
            gap=total,
            **{f"share_{i}": x / total if total else None for i, x in zip((2, 3, 5), means)},
            reading=reading,
        ),
    )


def series(values, measure):
    return mean(values) if measure == "primary" else values[-1]


def group_row(rows):
    eligible = [x for x in rows if not x["ceiling"]]
    return dict(
        n=len(eligible),
        ceiling=len(rows) - len(eligible),
        above=sum(x["sign"] == 1 for x in eligible),
        below=sum(x["sign"] == -1 for x in eligible),
        positive="|".join(x["maze"] for x in eligible if x["sign"] == 1),
        negative="|".join(x["maze"] for x in eligible if x["sign"] == -1),
        verdict=group_verdict(rows),
    )


def descriptive(xs):
    ci = summarize(xs)
    return {k: v for k, v in ci.items() if k not in ("p", "sign")}


def calculate(scores, view, out):
    groups = defaultdict(list)
    by_time = defaultdict(lambda: defaultdict(list))
    for t, c in CONFIG.items():
        labels = metadata(t)
        steps = c["targets"]
        for s in SEEDS:
            for step in steps:
                differences(t, c["group"], scores[t, s, step])
        for i, arm, cap, l, r in contrasts(t):
            if view == TRAIN and i > 5:
                continue
            info = dict(
                **labels, view=view, arm=arm, cap=cap, comparison=i, left="/".join(l), right="/".join(r)
            )

            def pair(seed, step):
                point = scores[t, seed, step]
                return point[(cap,) + l], point[(cap,) + r]

            for step in steps:
                for s in SEEDS:
                    a, b = pair(s, step)
                    by_time[c["group"], arm, i, step][s].append(a - b)
            for m in MEASURES:
                left, right = [], []
                for s in SEEDS:
                    x, y = zip(*(pair(s, p) for p in steps))
                    a, b = series(x, m), series(y, m)
                    left.append(a)
                    right.append(b)
                    out["paired"].append(
                        dict(**info, measure=m, seed=s, left_score=a, right_score=b, difference=a - b)
                    )
                ci = summarize([a - b for a, b in zip(left, right)])
                ceiling = m == "final" and at_least(min(mean(left), mean(right)), 0.99)
                row = dict(
                    **info, measure=m, left_mean=mean(left), right_mean=mean(right), **ci, ceiling=ceiling
                )
                out["intervals"].append(row)
                groups[c["group"], arm, i, m].append(row)
    summary = {}
    for (group, arm, i, m), rows in groups.items():
        x = group_row(rows)
        summary[group, arm, i, m] = x
        out["groups"].append(dict(view=view, group=group, arm=arm, comparison=i, measure=m, **x))
    time = {}
    for (group, arm, i, step), seeds in by_time.items():
        values = [mean(seeds[s]) for s in SEEDS]
        time[group, arm, i, step] = values
        out["time"].append(
            dict(
                view=view,
                group=group,
                arm=arm,
                comparison=i,
                step=step,
                mazes=len(seeds[42]),
                **descriptive(values),
            )
        )
    return summary, time


def predictions(scores, summary, time, out):
    def record(prediction, arm, part, judgment, **fields):
        out["parts"].append(dict(prediction=prediction, arm=arm, part=part, judgment=judgment, **fields))

    t = "mazema"
    c = CONFIG[t]
    for arm in ARMS:
        ci = summarize([scores[t, s, c["targets"][-1]][c["cap"], arm, O] for s in SEEDS])
        record(
            "P1",
            arm,
            "observation_goal >= 0.95",
            "supported" if at_least(ci["raw_mean"], 0.95) else "contradicted",
            **ci,
        )
        delta = next(
            x
            for x in out["intervals"]
            if x["task"] == t
            and x["arm"] == arm
            and x["measure"] == "final"
            and x["comparison"] == 2
            and x["view"] == FULL
        )
        record("P1", arm, "2 > 0", signed_prediction(delta, 1), **{k: delta[k] for k in ci})
    a, diff, shares = decomposition({i: time["no_aliasing", GOAL, i, 30000] for i in (2, 3, 5)})
    record("P2", GOAL, "2 > 0", signed_prediction(a, 1), **a)
    record("P2", GOAL, "2 - 3 > 0", signed_prediction(diff, 1), **diff)
    out["decomposition"].append(shares)
    for arm in ARMS:
        x = summary["aliasing", arm, 4, "final"]
        record(
            "P3",
            arm,
            "4 worsens",
            direction(x["verdict"], "worsens"),
            group="aliasing",
            measure="final",
            **x,
        )
    for group in GROUPS:
        for measure in MEASURES:
            both = []
            for arm in ARMS:
                x = summary[group, arm, 1, measure]
                status = direction(x["verdict"], "improves")
                record("P4", arm, "1 improves", status, group=group, measure=measure, **x)
                both.append(status)
            out["separating-goals"].append(
                dict(group=group, measure=measure, allowed=parts(both) == "supported")
            )
    for p, n in zip(("P1", "P2", "P3", "P4"), (4, 2, 2, 8)):
        judgments = [x["judgment"] for x in out["parts"] if x["prediction"] == p]
        require(len(judgments) == n, "part count")
        status = parts(judgments)
        out["predictions"].append(
            dict(
                prediction=p,
                judgment=status,
                reading=shares["reading"]
                if p == "P2"
                else "allowed"
                if status == "supported"
                else "withdrawn"
                if p == "P1" and status == "contradicted"
                else "withheld",
            )
        )


def statistics(scores, train, out):
    summary, time = calculate(scores, FULL, out)
    main = list(out["intervals"])
    out["holm"].append(dict(family=len(main), **holm(main)))
    out["zero-variance"] = zero_variance(main)
    predictions(scores, summary, time, out)
    calculate(train, TRAIN, out)
    for t, c in CONFIG.items():
        for arm in ARMS:
            for v in VALUES:
                for label, cap in (("L", c["cap"]), ("extended", 100)):
                    for step in c["targets"]:
                        xs = [scores[t, s, step][cap, arm, v] for s in SEEDS]
                        out["curves"].append(
                            dict(
                                **metadata(t),
                                arm=arm,
                                valuation=v,
                                limit=label,
                                cap=cap,
                                step=step,
                                **descriptive(xs),
                            )
                        )
    for view in (FULL, TRAIN):
        for t in CONFIG:
            for s in SEEDS:
                for m in MEASURES:
                    data = scores if view == FULL else train
                    rows = [data[t, s, p] for p in CONFIG[t]["targets"]]
                    differences(
                        t, CONFIG[t]["group"], {k: series([r[k] for r in rows], m) for k in rows[0]}
                    )

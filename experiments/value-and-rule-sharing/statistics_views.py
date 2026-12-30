from collections import defaultdict
from statistics import mean

from protocol import ARMS, CONFIG, SEEDS, VALUES, require
from analysis import MEASURES, signed_prediction, verdict
from contrasts import summarize
from control import metadata
from grid_statistics import direction, parts
from multiplicity import at_least

GROUPS = ("no_aliasing", "aliasing")
S, G, OG, _, Q, O, FC, FO = VALUES
CELLS = (S, O, G, OG)
TERMS = {
    "F1": (O, S),
    "F2": (OG, O),
    "F3": (G, O),
    "F4": (OG, G, O, S),
    "G1": (OG, FC),
    "G2": (OG, FO),
    "G3": (FO, FC),
    "G4": (FC, Q),
}
EXTRA_TERMS = {"separate_goals": (G, S, OG, O), "separate_observations": (O, S, OG, G)}
TIME_TERMS = {**TERMS, **EXTRA_TERMS, "goal-shared": (G, S), "observation_goal-goal": (OG, G)}


def contrast(values, name):
    a, b, *rest = (values[v] for v in TIME_TERMS[name])
    if not rest:
        return a - b
    c, d = rest
    if name == "F4":
        return (a - b) - (c - d)
    return ((a - b) + (c - d)) / 2


def check_sums(values, differences):
    g1, g2, g3, g4 = (differences[f"G{i}"] for i in range(1, 5))
    require(abs(g1 - (g2 + g3)) <= 1e-12, "G1 = G2 + G3")
    require(abs((g1 + g4) - (values[OG] - values[Q])) <= 1e-12, "G1 + G4 = observation_goal − action_table")


def level_checks(values):
    require(set(values) == set(VALUES) and all(0 <= v <= 1 + 1e-12 for v in values.values()), "policy levels")
    check_sums(values, {name: contrast(values, name) for name in ("G1", "G2", "G3", "G4")})


def is_ceiling(name, measure, means):
    if measure != "final":
        return False
    a, b = TERMS[name][:2]
    return at_least(means[a], 0.99) and at_least(means[b], 0.99)


def group_view(name, rows):
    eligible = [r for r in rows if not r["ceiling"]]
    positive = [r["maze"] for r in eligible if r["sign"] == 1]
    negative = [r["maze"] for r in eligible if r["sign"] == -1]
    label = verdict(len(positive), len(negative), len(eligible))
    if name == "F4":
        label = {"improves": "positive", "worsens": "negative"}.get(label, label)
    return dict(n=len(eligible), ceiling=len(rows)-len(eligible), above=len(positive), below=len(negative),
                positive="|".join(positive), negative="|".join(negative), verdict=label,
                **summarize_group_effect(eligible))


def summarize_group_effect(eligible):
    if not eligible:
        return dict(eligible_mean=None)
    return dict(eligible_mean=mean(x["raw_mean"] for x in eligible))


def paired_maze_average(by_seed, seeds=SEEDS):
    counts = {len(by_seed[seed]) for seed in seeds}
    require(len(counts) == 1 and min(counts) > 0, "uneven maze pairing")
    return [mean(by_seed[seed]) for seed in seeds]


def calculate(points, view, out):
    groups = defaultdict(list)
    by_time = defaultdict(lambda: defaultdict(list))
    by_maze = {}
    expected = {(task, arm, seed, step) for task in CONFIG for arm in ARMS for seed in SEEDS
                for step in CONFIG[task]["targets"]}
    require(points.keys() == expected, "complete study checkpoint grid")
    for task, c in CONFIG.items():
        labels = metadata(task)
        targets = c["targets"]
        for arm in ARMS:
            main = dict(**labels, view=view, arm=arm, cap=c["cap"])
            for p in targets:
                levels = [points[task, arm, s, p] for s in SEEDS]
                for values in levels:
                    level_checks(values)
                for name in TIME_TERMS:
                    deltas = [contrast(values, name) for values in levels]
                    for s, delta in zip(SEEDS, deltas):
                        by_time[c["group"], arm, name, p][s].append(delta)
                    out["maze-time"].append(dict(**main, comparison=name, step=p, **summarize(deltas)))
            for measure in MEASURES:
                steps = targets if measure == "primary" else [targets[-1]]
                values = {
                    seed: {v: mean(points[task, arm, seed, p][v] for p in steps) for v in VALUES}
                    for seed in SEEDS
                }
                for level in values.values():
                    level_checks(level)
                levels_mean = {v: mean(val[v] for val in values.values()) for v in VALUES}
                for name, terms in TERMS.items():
                    a, b, *rest = terms
                    row_info = dict(**main, comparison=name, measure=measure,
                                    left=a, right=b, subtracted_left=rest[0] if rest else "",
                                    subtracted_right=rest[1] if rest else "")
                    deltas = [contrast(values[seed], name) for seed in SEEDS]
                    for seed, delta in zip(SEEDS, deltas):
                        out["paired"].append(dict(
                            **row_info, seed=seed, difference=delta,
                            **{v: values[seed][v] for v in TERMS[name]},
                        ))
                    row = dict(**row_info, left_mean=levels_mean[a], right_mean=levels_mean[b],
                               ceiling=is_ceiling(name, measure, levels_mean), **summarize(deltas))
                    out["intervals"].append(row)
                    groups[c["group"], arm, name, measure].append(row)
                    by_maze[task, arm, name, measure] = row
    summary = {}
    for (group, arm, name, measure), rows in groups.items():
        result = group_view(name, rows)
        summary[group, arm, name, measure] = result
        out["groups"].append(dict(view=view, group=group, arm=arm, comparison=name, measure=measure, **result))
    time = {}
    for (group, arm, name, step), seeds in by_time.items():
        series = paired_maze_average(seeds)
        time[group, arm, name, step] = series
        out["time"].append(dict(view=view, group=group, arm=arm, comparison=name, step=step,
                                mazes=len(seeds[42]), **summarize(series)))
    return summary, time, by_maze


def predictions(summary, time, by_maze, out):
    def record(prediction, arm, part, judgment, **fields):
        out["parts"].append(dict(prediction=prediction, arm=arm, part=part, judgment=judgment, **fields))

    no_aliasing = "no_aliasing"
    for arm in ARMS:
        for pred, name in (("P1", "F2"), ("P2", "F3")):
            for group in GROUPS:
                for measure in MEASURES:
                    result = summary[group, arm, name, measure]
                    record(pred, arm, f"{name} improves", direction(result["verdict"], "improves"),
                           group=group, measure=measure, **result)
        row = by_maze["mazema", arm, "F3", "final"]
        record("P3", arm, "F3 above zero", signed_prediction(row, 1),
               maze=row["maze"], measure="final",
               **{k: row[k] for k in ("raw_mean", "low", "high", "se", "p")})
        for pred, name in (("P4", "F4"), ("P6", "G1")):
            ci = summarize(time[no_aliasing, arm, name, 30000])
            record(pred, arm, f"{name} above zero", signed_prediction(ci, 1), group=no_aliasing, step=30000, **ci)
        result = summary[no_aliasing, arm, "G3", "primary"]
        record("P5", arm, "G3 improves", direction(result["verdict"], "improves"),
               group=no_aliasing, measure="primary", **result)
    for i, size in enumerate((8, 8, 2, 2, 2, 2), 1):
        pred = f"P{i}"
        judgments = [r["judgment"] for r in out["parts"] if r["prediction"] == pred]
        require(len(judgments) == size, "registered prediction parts")
        out["predictions"].append(dict(prediction=pred, judgment=parts(judgments)))


def readings(summary, time, out):
    for group in GROUPS:
        for measure in MEASURES:
            def both(name, verdict_name):
                return all(summary[group, arm, name, measure]["verdict"] == verdict_name for arm in ARMS)

            for name in TERMS:
                for arm in ARMS:
                    result = summary[group, arm, name, measure]
                    out["arm-readings"].append(dict(group=group, measure=measure, arm=arm, comparison=name, **result))
            out["readings"].append(dict(
                group=group, measure=measure, F2_both=both("F2", "improves"), F3_both=both("F3", "improves"),
                G1_both=both("G1", "improves"),
                G3_and_G2=both("G3", "improves") and both("G2", "improves"),
                G3_without_G2=both("G3", "improves") and all(
                    summary[group, arm, "G2", measure]["verdict"] != "improves" for arm in ARMS
                ),
                G2_cost=both("G2", "worsens"), G4_cost=both("G4", "worsens"),
            ))
    for arm in ARMS:
        for name in ("F1", "observation_goal-goal", "F4", "G1", "G3"):
            out["at-30k"].append(dict(arm=arm, group="no_aliasing", comparison=name,
                                     **summarize(time["no_aliasing", arm, name, 30000])))


def holm(rows):
    expected = {(t, a, name, m) for t in CONFIG for a in ARMS for name in TERMS for m in MEASURES}
    require(len(rows) == len(expected) == 896 and expected == {
        (r["task"], r["arm"], r["comparison"], r["measure"]) for r in rows
    }, "Holm family")
    counts = dict(above=0, below=0)
    for remaining, x in zip(range(len(rows), 0, -1), sorted(rows, key=lambda x: x["p"])):
        if x["p"] > 0.05 / remaining:
            break
        counts["above" if x["mean"] > 0 else "below"] += 1
    return dict(family=len(rows), **counts)

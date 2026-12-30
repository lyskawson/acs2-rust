import json
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
from statistics import mean

from inputs import AT, CONFIG, G, O, OG, S, SL, SEEDS, parent, require, source
from protocols import accessible, distances, geometries, goals, universe, SHARED
from frozen import hit, moves, probabilities

CONTROL = {S: S, G: S, O: OG, OG: OG, SL: SL, AT: AT}


@lru_cache(None)
def test(task):
    return universe(task, "test")


@lru_cache(None)
def omitted(task):
    return {(s, g) for s, g in test(task) if s not in accessible(task, g)[1]}


def outcomes(values, v):
    return {(tuple(x["start"]), tuple(x["goal"])): int(x["success"]) for x in values[v]["L"]["starts"]}


def eligible(task):
    return {
        g: sorted(
            s
            for s, goal in test(task) - omitted(task)
            if g == goal
            and distances(task, g)[s] is not None
            and distances(task, g)[s] <= CONFIG[task]["cap"]
        )
        for g in goals(task)
    }


def nearest(targets, budget, n_cells):
    return min(targets, key=lambda x: abs(x * n_cells - budget))


def checkpoint(task, mode):
    targets = parent.assignment(task, SHARED, 42, goals(task)[0])["targets"]
    if mode == "last":
        return targets[-1]
    return nearest(targets, CONFIG[task]["targets"][-1], len(geometries()[task]["walkable_cells"]))


def goal_mean(results, starts):
    return mean(mean(results[s, g] for s in cells) for g, cells in starts.items() if cells)


def control_source(spec):
    require(spec["goal"] is not None, "control goal")
    folder, members = parent.source_index(0)
    member = f"runs/{parent.key(spec)}/measurements.jsonl"
    path = folder / member
    require(parent.digest(path) == members[member], f"control digest {member}")
    return path


def controls(task, starts, seed):
    steps = {checkpoint(task, m) for m in ("last", "equal_steps")}
    data = {step: {v: {} for v in set(CONTROL.values())} for step in steps}
    for g in starts:
        spec = parent.assignment(task, SHARED, seed, g)
        path = control_source(spec)
        with path.open("rb") as stream:
            for step, line in zip(spec["targets"], stream):
                if step not in steps:
                    continue
                row = json.loads(line)
                require(row["nominal_step"] == step, "control point")
                for v in data[step]:
                    data[step][v].update(outcomes(row["values"], v))
    return {(step, v): goal_mean(r, starts) for step, values in data.items() for v, r in values.items()}


def twins(geo):
    counts = Counter(geo["perceptions"])
    return {tuple(g) for g, p in zip(geo["walkable_cells"], geo["perceptions"]) if counts[p] > 1}


def optimal_moves(run):
    task = run["task"]
    geo = geometries()[task]
    cells = geo["walkable_cells"]
    result = {SL: {}, AT: {}}
    with source(run, "decisions").open("rb") as stream:
        for _ in range(2 * len(cells) * (len(cells) - 1) * 8):
            next(stream)
        for j, g in enumerate(cells):
            for i, s in enumerate(cells):
                if i == j:
                    continue
                block = moves(stream, run["targets"][-1], s, g)
                d = geo["distances"][i][j]
                if d is None:
                    continue
                successors = geo["successors"][i]
                for v in result:
                    p = probabilities(block, successors, i, v)
                    result[v][tuple(s), tuple(g)] = sum(
                        w for a, w in p.items() if geo["distances"][successors[a]][j] == d - 1
                    )
        require(not stream.read(1), "archive end")
    return result


def split_stats(results, twin_goals):
    require(results[SL].keys() == results[AT].keys(), "twin pairs")
    stats = Counter()
    for pair, x in results[SL].items():
        twin = pair[1] in twin_goals
        stats[twin, "n"] += 1
        stats[twin, SL] += x
        stats[twin, AT] += results[AT][pair]
    return stats


def twin_rows(by_task, label, arm):
    seeds = len(SEEDS) if label == "success_L" else 5
    for weighting in ("pairs", "mazes"):
        totals = defaultdict(float)
        for t, stats in by_task.items():
            n = stats[True, "n"] + stats[False, "n"]
            weight = 1 / n if weighting == "mazes" else 1
            for k, x in stats.items():
                totals[k] += x * weight
        total = totals[True, "n"] + totals[False, "n"]
        gaps = {b: (totals[b, AT] - totals[b, SL]) / total for b in (True, False)}
        for b in (True, False):
            n = totals[b, "n"]
            yield dict(
                metric=label,
                arm=arm,
                seeds=seeds,
                weighting=weighting,
                twin=b,
                pairs=sum(x[b, "n"] for x in by_task.values()) // seeds,
                pair_share=n / total,
                state_list=totals[b, SL] / n,
                action_table=totals[b, AT] / n,
                contribution=gaps[b],
                whole_gap=sum(gaps.values()),
                gap_share=gaps[b] / sum(gaps.values()),
            )


def random_walk(task):
    geo = geometries()[task]
    cells = list(map(tuple, geo["walkable_cells"]))
    graph = geo["successors"]
    cap = CONFIG[task]["cap"]
    hidden = omitted(task) if CONFIG[task]["group"] == "no_aliasing" else set()
    totals = Counter()
    pairs = {}
    for j, g in enumerate(cells):
        counts = [int(i == j) for i in range(len(cells))]
        starts = [i for i, s in enumerate(cells) if (s, g) in test(task)]
        for step in range(1, 101):
            counts = [8**step if i == j else sum(counts[k] for k in row) for i, row in enumerate(graph)]
            if step in (cap, 100):
                totals[step] += sum(counts[i] for i in starts)
            if step == cap and any((cells[i], g) in hidden for i in starts):
                changing = [[k for k in row if k != i] for i, row in enumerate(graph)]
                values = hit([[(k, 1 / len(row)) for k in row] for row in changing], j, cap)
                for i in starts:
                    if (cells[i], g) in hidden:
                        pairs[cells[i], g] = dict(
                            distance=geo["distances"][i][j],
                            changing=len(changing[i]),
                            random_eight=counts[i] / 8**cap,
                            random_changing=values[i],
                        )
    levels = {step: Fraction(x, len(test(task)) * 8**step) for step, x in totals.items()}
    ref = CONFIG[task]["registration"]["blocks"]["test"]
    require(
        levels[cap] == Fraction(ref["random_floor_exact"]) and float(levels[cap]) == ref["random_floor"],
        "random floor",
    )
    require(pairs.keys() == hidden, "untrainable set")
    return dict(L=float(levels[cap]), steps100=float(levels[100])), pairs

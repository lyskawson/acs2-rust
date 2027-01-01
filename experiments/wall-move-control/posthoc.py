import subprocess
from collections import Counter
from functools import lru_cache

from walks import (
    ARMS,
    CONFIG,
    FC,
    FO,
    GROUPS,
    OG,
    ROOT,
    SEEDS,
    VALUES,
    block,
    choose,
    full_run,
    geometries,
    parent,
    probabilities,
    require,
    universe,
    walk,
)
from summaries import collect, interval, steps, valid_mean, write

DELIVERY = "f252b8d59a2ed7b7dd90bf08077e5a76ff07e72879b894ceccb032057fd1d3bd"
LABEL = "post hoc"
METRICS = (
    "no optimal/rules",
    "known",
    "rules_open, OG ties by moves",
    "original, OG ties by moves",
    "at zero/all",
    "above zero/all",
    "at zero/false",
)
MODES = ("original", "rules_open")
KERNELS = ("FC", "known", "FO both_open", "FO rules_open", "FO", "OG", "original", "rules_open")


def by_move(scores, successors, current, mode):
    require(mode in MODES, "post hoc choice")
    eligible = [a for a, x in enumerate(scores) if x is not None]
    if not eligible:
        return dict.fromkeys(range(8), 1 / 8)
    if mode == "rules_open":
        changing = [a for a, j in enumerate(successors) if j != current]
        eligible = [a for a in changing if scores[a] is not None]
        if not eligible:
            return dict.fromkeys(changing, 1 / len(changing))
    top = max(scores[a] for a in eligible)
    best = [a for a in eligible if scores[a] == top]
    return dict.fromkeys(best, 1 / len(best))


def decision(rows, geo, i, j):
    successors = geo["successors"][i]
    fc = [r["scores"][VALUES.index(FC)] for r in rows]
    og = [r["scores"][VALUES.index(OG)] for r in rows]
    rules = any(x is not None for x in fc)
    distance = geo["distances"][i][j]
    covered = any(
        x is not None and distance is not None and geo["distances"][k][j] == distance - 1
        for x, k in zip(fc, successors)
    )
    fo, _, _ = choose(rows, successors, i, FO)
    policies = {
        "FC": probabilities(rows, successors, i, FC),
        "known": probabilities(rows, successors, i, FC, "known_moves"),
        "FO both_open": fo["both_open"],
        "FO rules_open": fo["rules_open"],
        "FO": fo["original"],
        "OG": probabilities(rows, successors, i, OG),
    }
    for m in MODES:
        policies[m] = by_move(og, successors, i, m)
    top = max((x for x in og if x is not None), default=None)
    wall = sum(p for a, p in policies["OG"].items() if successors[a] == i)
    costs = (
        rules,
        rules and not covered,
        wall if top == 0 else 0,
        wall if top is not None and top > 0 else 0,
    )
    return policies, costs


def point(task, stream, step):
    geo = geometries()[task]
    cells = geo["walkable_cells"]
    pairs = universe(task, "test")
    cap = CONFIG[task]["cap"]
    hits = Counter()
    rules = missing = zero = positive = all_og = 0.0
    n = 0
    for j, goal in enumerate(cells):
        kernels = {k: [None] * len(cells) for k in KERNELS}
        starts = []
        costs = {}
        for i, start in enumerate(cells):
            if i == j:
                continue
            if (tuple(start), tuple(goal)) in pairs:
                starts.append(i)
            rows = block(stream, [], step, start, goal)
            policies, costs[i] = decision(rows, geo, i, j)
            for k, p in policies.items():
                kernels[k][i] = [(geo["successors"][i][a], w) for a, w in p.items()]
        n += len(starts)
        for k, edges in kernels.items():
            success, _, visits = walk(edges, j, starts, cap, cap)
            hits[k] += success
            if k == "FC":
                for i, (chosen, absent, _, _) in costs.items():
                    rules += visits[i] * chosen
                    missing += visits[i] * absent
            elif k == "OG":
                all_og += sum(visits)
                for i, (_, _, z, p) in costs.items():
                    zero += visits[i] * z
                    positive += visits[i] * p
    require(n == len(pairs) > 0 and all_og >= n, "post hoc test coverage")
    return dict(
        zip(
            METRICS,
            (
                missing / rules if rules else None,
                (hits["FO both_open"] - hits["known"]) / n,
                (hits["rules_open"] - hits["FO rules_open"]) / n,
                (hits["original"] - hits["FO"]) / n,
                zero / all_og,
                positive / all_og,
                zero / (zero + positive) if zero + positive else None,
            ),
        )
    )


@lru_cache(None)
def members():
    return parent.load_plan(ROOT / "delivery/sha256.json", DELIVERY)["members"]


def run(task, arm, seed):
    spec = full_run(task, arm, seed)
    name = f"runs/{parent.key(spec)}/decisions.jsonl.zst"
    path = ROOT / name
    require(parent.digest(path) == members()[name], f"post hoc source {name}")
    with subprocess.Popen(["zstd", "-qdc", str(path)], stdout=subprocess.PIPE) as z:
        records = [point(task, z.stdout, step) for step in spec["targets"]]
        require(not z.stdout.read(1) and z.wait() == 0, "post hoc decision coverage")
    return records


def series(targets, records):
    require(len(targets) == len(records), "post hoc checkpoints")
    result = {step: {k: (r[k], int(r[k] is None)) for k in METRICS} for step, r in zip(targets, records)}
    result["final"] = result[targets[-1]]
    result["primary"] = {
        k: (valid_mean(r[k] for r in records), sum(r[k] is None for r in records)) for k in METRICS
    }
    return result


def table(seeds):
    require(set(seeds) == set(SEEDS), "post hoc seeds")
    for a in ARMS:
        for group, tasks in GROUPS.items():
            panel = {(t, s): series(CONFIG[t]["targets"], seeds[s][a][t]) for t in tasks for s in SEEDS}
            for step in steps(tasks):
                values, empty = collect(panel, tasks, step)
                for k, xs in values.items():
                    yield dict(
                        analysis=LABEL,
                        group=group,
                        arm=a,
                        step=step,
                        horizon="L",
                        metric=k,
                        empty=empty[k],
                        **interval(xs),
                    )


def save(folder, target, commit):
    data = {}
    for s in SEEDS:
        result = parent.read(folder / f"{s}.json")
        require(
            result["analysis"] == LABEL and result["seed"] == s and result["commit"] == commit,
            "post hoc seed provenance",
        )
        data[s] = result["data"]
    write(target, table(data))

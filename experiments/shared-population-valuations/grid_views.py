import json
from collections import defaultdict
from statistics import mean

from protocols import (
    ARMS,
    CONFIG,
    PAIR,
    SEEDS,
    VALUES,
    SHARED,
    accessible,
    assignment,
    digest,
    distances,
    geometries,
    goals,
    key,
    require,
    universe,
)
from control import eligibility, metadata
from decisions import optimal
from design import cell, goal_cell

TRUE = "state_list_true"


def weighted(t, records, archive=False):
    def pair(x):
        if archive:
            return cell(x["start"]), goal_cell(x["goal"])
        return tuple(x["start"]), tuple(x["goal"])

    labels = [pair(x) for x in records]
    require(len(labels) == len(set(labels)) and set(labels) == universe(t, "test"), "test block")
    kept = [x for (s, g), x in zip(labels, records) if s in accessible(t, g)[1]]
    require(kept and all(x["weight"] > 0 for x in kept), "trainable weights")
    return sum(x["weight"] for x in kept if x["success"]) / sum(x["weight"] for x in kept)


def two_cells(data):
    best = optimal("mazema")
    moves = {}
    for b in [data["L"], *data["other_blocks"].values()]:
        for x in b["starts"]:
            k = tuple(x["start"]), tuple(x["goal"])
            require(k not in moves, "duplicate MazeMA move")
            moves[k] = x["first_action"]
    u, v = (3, 2), (3, 6)
    goals = [g for s, g in best if s == u and g != v and best[u, g].isdisjoint(best[v, g])]
    require(len(goals) == 11 and moves.keys() == best.keys(), "two-cell coverage")
    return sum(all(moves[s, g] in best[s, g] for s in (u, v)) for g in goals)


def probability(rows, v, optimal_actions):
    require(len(rows) == 8 and optimal_actions, "move population")

    def score(x):
        if v == 5:
            return x["v_true"] if x["scores"][3] is not None else None
        return x["scores"][v]

    candidates = [
        (a, score(x), x["ties"][v] if v < 3 else 1) for a, x in enumerate(rows) if score(x) is not None
    ]
    if not candidates:
        return len(optimal_actions) / 8
    best = max(x for _, x, _ in candidates)
    weights = {a: w for a, x, w in candidates if x == best}
    require(min(weights.values()) > 0, "empty tie")
    return sum(w for a, w in weights.items() if a in optimal_actions) / sum(weights.values())


def decision_view(out, path, r):
    t = r["task"]
    cells = geometries()[t]["walkable_cells"]
    n = len(cells) * (len(cells) - 1)
    best = optimal(t)
    with path.open("rb") as stream:
        for step in (30000, 100000, r["targets"][-1]):
            totals = [[] for _ in range(6)]
            for goal in cells:
                for start in cells:
                    if start == goal:
                        continue
                    rows = [json.loads(next(stream)) for _ in range(8)]
                    require(
                        all(
                            x["step"] == step
                            and x["goal"] == goal
                            and x["start"] == start
                            and x["action"] == a
                            for a, x in enumerate(rows)
                        ),
                        "decision sequence",
                    )
                    k = tuple(start), tuple(goal)
                    if k not in best:
                        continue
                    for v, total in enumerate(totals):
                        total.append(probability(rows, v, best[k]))
            for name, total in zip((*VALUES, TRUE), totals):
                require(len(total) == len(best), "reachable pairs")
                out["moves-seed"].append(
                    dict(
                        **metadata(t),
                        arm=r["arm"],
                        seed=r["seed"],
                        step=step,
                        valuation=name,
                        eligible=len(best),
                        no_path=n - len(best),
                        optimal=mean(total),
                    )
                )
        require(not stream.read(1), "unexpected decision")


def average_views(out):
    for src, dst, field, seeds in [
        ("moves-seed", "moves", "optimal", PAIR),
        ("two-cells-seed", "two-cells", "share", SEEDS),
    ]:
        groups = defaultdict(list)
        for x in out[src]:
            groups[x["task"], x["arm"], x["step"], x["valuation"]].append(x)
        for rows in groups.values():
            require(sorted(r["seed"] for r in rows) == list(seeds), "view seeds")
            meta = {k: v for k, v in rows[0].items() if k not in ("seed", field, "solved")}
            out[dst].append(dict(**meta, seeds=len(seeds), **{field: mean(r[field] for r in rows)}))
    for arm in ARMS:
        for v in VALUES:
            rows = [x for x in out["resources"] if x["arm"] == arm and x["valuation"] == v]
            last = [x for x in rows if x["step"] == CONFIG[x["task"]]["targets"][-1]]
            require(len(last) == 560, "resource coverage")
            out["resource-totals"].append(
                dict(
                    arm=arm,
                    valuation=v,
                    final_mean_entries=mean(x["entries"] for x in last),
                    peak_entries=max(x["entries"] for x in rows),
                    final_mean_bytes=mean(x["logical_bytes"] for x in last),
                    peak_logical_bytes=max(x["logical_bytes"] for x in rows),
                    update_cpu=sum(x["update_cpu"] for x in last),
                    evaluation_cpu=sum(x["evaluation_cpu"] for x in rows),
                    joint_peak_rss_kib=max(x["joint_peak_rss_kib"] for x in last),
                )
            )


def without_unreachable(out, root, members):
    excluded = 0
    for t, c in CONFIG.items():
        by_seed = defaultdict(list)
        for g in goals(t):
            all_starts = eligibility(t, g, 100, "all")
            unreachable = {s for s in all_starts if distances(t, g)[s] is None}
            excluded += len(unreachable)
            for seed in SEEDS:
                r = assignment(t, SHARED, seed, g)
                rel = "runs/" + key(r) + "/measurements.jsonl"
                require(digest(root / rel) == members[rel], "control input")
                with (root / rel).open("rb") as stream:
                    for p in r["targets"]:
                        x = json.loads(next(stream))
                        require(x["assignment"] == r and x["nominal_step"] == p, "control provenance")
                        for view in ("all", "test"):
                            starts = eligibility(t, g, 100, view) - unreachable
                            if not starts:
                                continue
                            for v in VALUES:
                                values = [
                                    a["success"]
                                    for a in x["values"][v]["extended"]["starts"]
                                    if tuple(a["start"]) in starts
                                ]
                                require(len(values) == len(starts), "control starts")
                                by_seed[p, view, v, seed].append(mean(values))
        for p in r["targets"]:
            for view in ("all", "test"):
                row = dict(**metadata(t), scope="post hoc", step=p, view=view, cap=100)
                for v in VALUES:
                    series = [by_seed[p, view, v, s] for s in SEEDS]
                    row[v] = mean(mean(x) for x in series) if series[0] else None
                    row["goals"] = len(series[0])
                out["post-hoc-control-100"].append(row)
    require(excluded == 20, "single-goal no-path count")

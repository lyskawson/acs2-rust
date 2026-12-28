from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from statistics import median

from design import A, R, ABLATION, PLAN, cell, goal_cell, load_plan, require

METRICS = ("F", "conflict", "compatible", "two_cells")


@lru_cache(None)
def geometries():
    return {g["task"]: g for g in load_plan(ABLATION / "geometry.json", PLAN["geometry_sha256"])}


@lru_cache(None)
def optimal(task):
    g = geometries()[task]
    cells = list(map(tuple, g["walkable_cells"]))
    distances = g["distances"]
    return {
        (start, goal): frozenset(
            a for a, nxt in enumerate(g["successors"][i]) if distances[nxt][j] == distances[i][j] - 1
        )
        for i, start in enumerate(cells)
        for j, goal in enumerate(cells)
        if i != j and distances[i][j] is not None
    }


def ratio(count, n):
    return count / n if n else None


def first_moves(moves, best):
    starts = defaultdict(list)
    solved = 0
    for pair, a in moves.items():
        choices = best[pair]
        hit = a in choices
        solved += hit
        starts[pair[0]].append((choices, hit))
    counts = [0, 0]
    successes = [0, 0]
    for group in starts.values():
        for (x, a), (y, b) in combinations(group, 2):
            k = int(not x.isdisjoint(y))
            counts[k] += 1
            successes[k] += a and b
    return dict(
        pairs=len(moves),
        optimal=solved,
        F=ratio(solved, len(moves)),
        conflicts=counts[0],
        solved_conflicts=successes[0],
        conflict=ratio(successes[0], counts[0]),
        compatibles=counts[1],
        solved_compatibles=successes[1],
        compatible=ratio(successes[1], counts[1]),
    )


def pair_map(records):
    moves = {(cell(x["start"]), goal_cell(x["goal"])): x["first_action"] for x in records}
    require(len(moves) == len(records), "duplicate start and goal")
    return moves


def decisions(task, blocks):
    best = optimal(task)
    result = first_moves(pair_map(blocks["test"]["starts"]), best)
    if task == "mazema":
        both = pair_map([x for b in blocks.values() for x in b["starts"]])
        u, v = (3, 2), (3, 6)
        goals = [g for s, g in best if s == u and g != v and best[u, g].isdisjoint(best[v, g])]
        require(len(goals) == 11 and both.keys() == best.keys(), "MazeMA coverage")
        solved = sum(both[u, g] in best[u, g] and both[v, g] in best[v, g] for g in goals)
        result.update(solved_two_cells=solved, two_cells=solved / 11)
    return result


def archive_check(records):
    results = []
    for arm in (A, R):
        rows = [r for r in records if r["agent"] == arm and r["final"] and r["seed"] <= 46]
        by_task = defaultdict(list)
        for r in rows:
            if r["group"] == "no_aliasing" and r["conflicts"]:
                by_task[r["task"]].append(r)
        rates = [
            sum(r["solved_conflicts"] for r in group) / sum(r["conflicts"] for r in group)
            for group in by_task.values()
        ]
        results.append(
            dict(
                agent=arm,
                mazes=len(rates),
                median=median(rates),
                solved_two_cells=sum(r["solved_two_cells"] for r in rows if r["task"] == "mazema"),
                two_cell_cases=55,
            )
        )
    return results

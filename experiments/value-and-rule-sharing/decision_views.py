import json
from collections import Counter, defaultdict
from statistics import mean

from protocol import VALUES, key, read, require
from control import metadata
from decisions import optimal
from protocols import geometries


def probabilities(rows, v):
    scores = [row["scores"][v] for row in rows]
    top = max((x for x in scores if x is not None), default=None)
    if top is None:
        return [1 / 8] * 8, False
    def weight(row):
        if v < 3:
            return row["ties"][v]
        if v >= 5:
            return row["added_ties"][v-5]
        return 1
    counts = [weight(row) if score == top else 0 for row, score in zip(rows, scores)]
    total = sum(counts)
    require(total > 0, "winning move denominator")
    return [w / total for w in counts], True


def view(path, run, tables):
    task = run["task"]
    cells = geometries()[task]["walkable_cells"]
    optimal_moves = optimal(task)
    n = len(cells) * (len(cells) - 1)
    with path.open("rb") as stream:
        for step in dict.fromkeys((30000, 100000, run["targets"][-1])):
            totals = defaultdict(Counter)
            by_cell = defaultdict(Counter)
            for goal in cells:
                for start in cells:
                    if start == goal:
                        continue
                    rows = [json.loads(next(stream)) for _ in range(8)]
                    require(all(r["step"] == step and r["start"] == start and r["goal"] == goal
                                and r["action"] == a for a, r in enumerate(rows)), "decision row sequence")
                    best = optimal_moves.get((tuple(start), tuple(goal)))
                    for v, name in enumerate(VALUES):
                        prob, eligible = probabilities(rows, v)
                        stat = totals[name]
                        if best:
                            stat["optimal"] += sum(prob[a] for a in best)
                        stat["no_positive"] += not any(
                            r["scores"][v] is not None and r["scores"][v] > 0 for r in rows
                        )
                        by_cell[name, tuple(start)].update(dict(enumerate(prob)))
                        if eligible:
                            if v < 3 or v == 5:
                                index = v if v < 3 else 3
                                stat["goal_rule"] += sum(
                                    prob[a] * (row["goal_winner_share"][index] or 0.) for a, row in enumerate(rows)
                                )
                            elif v == 6:
                                stat["goal_rule"] += 1
            for v, name in enumerate(VALUES):
                stat = totals[name]
                tables["moves-seed"].append(dict(
                    **metadata(task), arm=run["arm"], seed=run["seed"], step=step, valuation=name,
                    eligible=len(optimal_moves), no_path=n-len(optimal_moves),
                    optimal_best=stat["optimal"]/len(optimal_moves),
                    most_common_best=mean(max(by_cell[name, tuple(c)].values())/(len(cells)-1) for c in cells),
                    no_positive=stat["no_positive"]/n,
                    goal_rule=stat["goal_rule"]/n if v not in (3, 4) else None,
                ))
        require(not stream.read(1), f"extra decisions {key(run)}")


def two_cells(data):
    best = optimal("mazema")
    moves = {
        (tuple(x["start"]), tuple(x["goal"])): x["first_action"]
        for block in (data["L"], *data["other_blocks"].values()) for x in block["starts"]
    }
    left, right = (3, 2), (3, 6)
    goals = [g for s, g in best if s == left and g != right and best[left, g].isdisjoint(best[right, g])]
    require(len(goals) == 11 and moves.keys() == best.keys(), "two MazeMA cells")
    return [
        dict(goal=g, left_move=moves[left, g], right_move=moves[right, g],
             left_optimal=moves[left, g] in best[left, g], right_optimal=moves[right, g] in best[right, g])
        for g in goals
    ]

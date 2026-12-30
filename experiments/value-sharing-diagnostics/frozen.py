import json
from contextlib import nullcontext
from statistics import mean

from inputs import CONFIG, FC, FO, OG, POLICIES, SHORT, VALUES, parent, require, source, verify_rows
from protocols import geometries, universe

VARIANTS = [(v, mode) for v in POLICIES for mode in ("original", "no_wall")] + [(FC, "known_moves")]


def probabilities(rows, successors, current, valuation, mode="original"):
    index = VALUES.index(valuation)
    allowed = [a for a, nxt in enumerate(successors) if mode == "original" or nxt != current]
    require(bool(allowed), "no changing move")
    scores = {}
    for a in allowed:
        r = rows[a]
        score = r["scores"][index]
        if score is None:
            if mode == "known_moves":
                scores[a] = (0, 1)
            continue
        if index < 3:
            ties = r["ties"][index]
        elif index >= 5:
            ties = r["added_ties"][index - 5]
        else:
            ties = 1
        scores[a] = (score, ties)
    if not scores:
        return {a: 1 / len(allowed) for a in allowed}
    best = max(s for s, _ in scores.values())
    top = {a: n for a, (s, n) in scores.items() if s == best}
    total = sum(top.values())
    require(total > 0, "empty tie")
    return {a: n / total for a, n in top.items()}


def hit(kernel, goal, cap):
    values = [float(i == goal) for i in range(len(kernel))]
    for _ in range(cap):
        values = [
            1.0 if i == goal else sum(p * values[j] for j, p in edges) for i, edges in enumerate(kernel)
        ]
    return values


def moves(stream, step, start, goal, reference=None):
    rows = []
    for a in range(8):
        line = next(stream)
        if reference is not None:
            require(line == next(reference), "decision identity")
        r = json.loads(line)
        require((r["step"], r["start"], r["goal"], r["action"]) == (step, start, goal, a), "decision index")
        rows.append(r)
    return rows


def exact(task, stream, step, reference):
    geo = geometries()[task]
    cells = geo["walkable_cells"]
    pairs = universe(task, "test")
    totals = {k: [] for k in VARIANTS}
    wall = covered = 0
    for j, g in enumerate(cells):
        kernels = {k: [None] * len(cells) for k in VARIANTS}
        for i, s in enumerate(cells):
            if i == j:
                continue
            rows = moves(stream, step, s, g, reference)
            successors = geo["successors"][i]
            for a, nxt in enumerate(successors):
                if nxt == i:
                    wall += 1
                    covered += rows[a]["scores"][VALUES.index(OG)] is not None
            for k, kernel in kernels.items():
                policy = probabilities(rows, successors, i, *k)
                kernel[i] = [(successors[a], p) for a, p in policy.items()]
        starts = [i for i, s in enumerate(cells) if (tuple(s), tuple(g)) in pairs]
        for k, kernel in kernels.items():
            value = hit(kernel, j, CONFIG[task]["cap"])
            totals[k].extend(value[i] for i in starts)
    require(all(len(x) == len(pairs) for x in totals.values()), "test coverage")
    return {f"{v}/{m}": mean(x) for (v, m), x in totals.items()}, covered / wall


def reduce_run(folder, spec, commit):
    rows = parent.read_rows(folder / "measurements.jsonl")
    verify_rows(rows, parent.read_rows(source(spec, "measurements")), spec, commit)
    first = source(spec, "decisions").open("rb") if spec["seed"] <= 46 else nullcontext()
    results = []
    with (folder / "decisions.jsonl").open("rb") as stream, first as ref:
        for step, row in zip(SHORT, rows):
            levels, wall = exact(spec["task"], stream, step, ref if step == 30000 else None)
            sampled = {v: row["values"][v]["L"]["success"] for v in POLICIES}
            results.append(dict(step=step, levels=levels, wall=wall, sampled=sampled))
        require(not stream.read(1), "unexpected decision")
        if ref is not None:
            require(json.loads(next(ref))["step"] == 100000, "archive boundary")
    return results


def check_sample(delta):
    require(abs(delta) <= 0.015, "exact vs sampled exceeds 1.5 percentage points")


def wall_table(records):
    for (arm, step), group in records.items():
        require(len(group) == 9 * 20, "wall grid")
        levels = {k: mean(r["levels"][f"{k[0]}/{k[1]}"] for r in group) for k in VARIANTS}
        base = levels[FO, "original"]
        gap = base - levels[OG, "original"]
        remaining = levels[FO, "no_wall"] - levels[OG, "no_wall"]
        for (v, m), level in levels.items():
            row = dict(
                arm=arm, step=step, valuation=v, variant=m, exact=level, full_observation_minus=base - level
            )
            if m == "original":
                sampled = mean(r["sampled"][v] for r in group)
                check_sample(level - sampled)
                row.update(sampled=sampled, exact_minus_sampled=level - sampled)
            if (v, m) == (OG, "no_wall"):
                row.update(
                    both_banned_gap=remaining,
                    share_removed=1 - remaining / gap,
                    wall_rule_share=mean(r["wall"] for r in group),
                )
            yield row

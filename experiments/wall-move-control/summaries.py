import csv
from collections import defaultdict
from math import sqrt
from statistics import mean, stdev

from walks import (
    ARMS,
    AT,
    CONFIG,
    FC,
    FO,
    GROUPS,
    LEGACY,
    MODES,
    OG,
    ROOT,
    RULES,
    SEEDS,
    SL,
    VALUES,
    VARIANTS,
    diagnostic,
    full_run,
    old_steps,
    parent,
    require,
    shares,
)
from frozen import check_sample
from grid_protocol import T19
from inputs import archived

WARNING = "No predictions with aliasing. Rules that specify the whole observation never anticipate a change at a wall."
GAPS = {"G1": (OG, FC), "G2": (OG, FO), "G3": (FO, FC)}
VIEWS = ("episodes", "pairs")
PARTS = {"W1": ("random_all", FC, "G3", "random_open", -1), "W2": ("false_all", OG, "G2", "rules_open", 1)}


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=[*row, "note"])
                writer.writeheader()
            writer.writerow(dict(row, note=WARNING if row.get("group") == "aliasing" else ""))
        require(writer is not None, f"empty table {path}")


def valid_mean(xs):
    items = [x for x in xs if x is not None]
    return mean(items) if items else None


def interval(xs):
    require(len(xs) == 20, "expected 20 seeds")
    valid = [x for x in xs if x is not None]
    m = valid_mean(valid)
    half = T19 * stdev(valid) / sqrt(20) if len(valid) == 20 else None
    return {
        "n": len(valid),
        "mean": m,
        "low": m - half if half is not None else None,
        "high": m + half if half is not None else None,
    }


def paired(a, b):
    require(len(a) == len(b) == 20, "paired seeds")
    return [x - y for x, y in zip(a, b)]


def steps(tasks):
    return [*sorted(set.intersection(*(set(CONFIG[t]["targets"]) for t in tasks))), "primary", "final"]


def metrics(row):
    x = {}
    for v, m in VARIANTS:
        for h in ("L", "100"):
            x["success", v, m, h] = row["levels"][v + "/" + m][h]
            if m == "original":
                x["sampled", v, m, h] = row["sampled"][v][h]
    for v in RULES:
        for view in VIEWS:
            for k, value in shares(row["counts"][v][view]).items():
                x[k, v, "rules_open" if k.startswith("blocked") else "original", view] = value
    return x


def series(rows):
    points = {r["step"]: metrics(r) for r in rows}
    keys = points[rows[0]["step"]]
    result = {s: {k: (x, int(x is None)) for k, x in data.items()} for s, data in points.items()}
    result["final"] = result[rows[-1]["step"]]
    result["primary"] = {
        k: (valid_mean(x[k] for x in points.values()), sum(x[k] is None for x in points.values()))
        for k in keys
    }
    return result


def collect(panel, tasks, step):
    values = {}
    omissions = {}
    for k in panel[tasks[0], SEEDS[0]][step]:
        blocks = [[panel[t, s][step][k] for t in tasks] for s in SEEDS]
        values[k] = [valid_mean(x for x, _ in block) for block in blocks]
        omissions[k] = sum(n for block in blocks for _, n in block)
    return values, omissions


def contrasts(values, h, gap):
    left, right = GAPS[gap]
    levels = {m: paired(values["success", left, m, h], values["success", right, m, h]) for m in MODES}
    base = levels["original"]
    ci = interval(base)
    for m, xs in levels.items():
        change = paired(xs, base)
        removed = 1 - mean(xs) / ci["mean"] if ci["low"] > 0 or ci["high"] < 0 else None
        yield m, xs, change, removed


def summarize(tables, meta, values, omissions):
    group = meta["task"] == "group"
    for (metric, v, m, view), xs in values.items():
        row = dict(**meta, valuation=v, variant=m, **interval(xs))
        if metric == "success":
            sampled = delta = None
            if m == "original":
                samples = values["sampled", v, m, view]
                sampled = mean(samples)
                delta = mean(paired(xs, samples))
                if group:
                    check_sample(delta)
            tables["success"].append(dict(**row, horizon=view, sampled=sampled, exact_minus_sampled=delta))
        elif metric != "sampled":
            tables["shares"].append(
                dict(**row, view=view, metric=metric, empty=omissions[metric, v, m, view])
            )
    changes = {}
    for h in ("L", "100"):
        for gap in GAPS:
            for m, xs, change, removed in contrasts(values, h, gap):
                tables["contrasts"].append(
                    dict(
                        **meta,
                        horizon=h,
                        contrast=gap,
                        variant=m,
                        **interval(xs),
                        **{"change_" + k: v for k, v in interval(change).items()},
                        removed=removed if group else None,
                    )
                )
                changes[gap, m, h] = change
    if meta["group"] == "no_aliasing":
        for name, (metric, v, gap, m, sign) in PARTS.items():
            for view in VIEWS:
                diff = paired(values[metric, v, "original", view], values[metric, FO, "original", view])
                tables["parts"].append(
                    dict(**meta, prediction=name, part=metric, view=view, **interval(diff))
                )
            for h in ("L", "100"):
                diff = [sign * x for x in changes[gap, m, h]]
                tables["parts"].append(dict(**meta, prediction=name, part=gap, view=h, **interval(diff)))


def predictions(parts):
    for name in PARTS:
        rows = [
            r
            for r in parts
            if r["task"] == "group"
            and r["step"] == "primary"
            and r["prediction"] == name
            and r["view"] in ("episodes", "L")
        ]
        require(
            len(rows) == 4
            and {(r["arm"], r["view"]) for r in rows} == {(a, v) for a in ARMS for v in ("episodes", "L")},
            "prediction scope",
        )
        verdict = "inconclusive"
        if all(r["low"] > 0 for r in rows):
            verdict = "supported"
        elif any(r["high"] < 0 for r in rows):
            verdict = "contradicted"
        for r in rows:
            yield dict(**r, verdict=verdict)


def moves(data, tasks, arm, point, seeds):
    task = tasks[0] if len(tasks) == 1 else "group"
    for v in VALUES:
        by_seed = [[data[t, arm, s, point][v] for t in tasks] for s in seeds]
        result = {
            "task": task,
            "maze": parent.NAMES.get(task, "group"),
            "group": CONFIG[tasks[0]]["group"],
            "arm": arm,
            "step": point,
            "valuation": v,
            "count": len(seeds),
        }
        for field in LEGACY:
            result[field] = valid_mean(valid_mean(x[field] for x in group) for group in by_seed)
        yield result


def twin_rows(data, arm, point, seeds):
    for weighting in ("pairs", "mazes"):
        total = defaultdict(float)
        for t in GROUPS["aliasing"]:
            for s in seeds:
                block = data[t, arm, s, point]
                n = sum(p[0] for p in block[SL]["by_class"].values())
                weight = 1 / n if weighting == "mazes" else 1
                for b in ("True", "False"):
                    count = block[SL]["by_class"][b][0]
                    total[b, "raw"] += count
                    total[b, "n"] += count * weight
                    for v in VALUES:
                        k, x = block[v]["by_class"][b]
                        require(k == count, "twin class")
                        total[b, v] += x * weight
        mass = total["True", "n"] + total["False", "n"]
        gaps = {b: (total[b, AT] - total[b, SL]) / mass for b in ("True", "False")}
        gap = sum(gaps.values())
        for b, contribution in gaps.items():
            n = total[b, "n"]
            yield dict(
                group="aliasing",
                metric="optimal_best",
                arm=arm,
                step=point,
                seeds=len(seeds),
                weighting=weighting,
                twin=b,
                pairs=int(total[b, "raw"]) // len(seeds),
                pair_share=n / mass,
                **{v: total[b, v] / n for v in VALUES},
                contribution=contribution,
                whole_gap=gap,
                gap_share=contribution / gap if gap else None,
            )


def check_archive(rows, path, keys, fields, metric=None):
    def index(r):
        return tuple(str(r[k]) for k in keys)

    current = {index(r): r for r in rows}
    max_error = 0.0
    with path.open() as f:
        for old in csv.DictReader(f):
            if metric and old["metric"] != metric:
                continue
            row = current.pop(index(old))
            for field in fields:
                if row[field] is None:
                    require(old[field] == "", "missing legacy score")
                else:
                    error = abs(row[field] - float(old[field]))
                    require(error <= 1e-12, f"legacy {index(old)} {field} {error}")
                    max_error = max(max_error, error)
    require(not current, "legacy coverage")
    return max_error


def legacy_tables(data, tables):
    checks = []
    for seeds in (SEEDS[:5], SEEDS):
        prior = []
        twins = []
        for arm in ARMS:
            for t, c in CONFIG.items():
                for point in old_steps(c):
                    prior.extend(moves(data, [t], arm, point, seeds))
            for point in (30000, 100000, "final"):
                twins.extend(twin_rows(data, arm, point, seeds))
                if len(seeds) == 20:
                    for tasks in GROUPS.values():
                        prior.extend(moves(data, tasks, arm, point, seeds))
        if len(seeds) == 5:
            error = check_archive(
                prior,
                archived("tables/moves.csv"),
                ("task", "maze", "group", "arm", "step", "valuation"),
                ("count", *LEGACY),
            )
            checks.append({"table": "moves", "rows": len(prior), "max_error": error})
            final = [r for r in twins if r["step"] == "final"]
            error = check_archive(
                final,
                diagnostic("tables/C.csv"),
                ("arm", "weighting", "twin"),
                ("seeds", "pairs", "pair_share", SL, AT, "contribution", "whole_gap", "gap_share"),
                "optimal_best",
            )
            checks.append({"table": "C", "rows": len(final), "max_error": error, "group": "aliasing"})
        else:
            tables["moves"] = prior
            tables["C"] = twins
    tables["legacy-checks"] = [dict(group="both", **checks[0]), checks[1]]


def generate(folder, binary, state):
    tables = defaultdict(list)
    require(not state["failed"], "failed allocations")
    data = {}
    for arm in ARMS:
        for group, members in GROUPS.items():
            panel = {}
            for task in members:
                for seed in SEEDS:
                    spec = full_run(task, arm, seed)
                    path = ROOT / "runs" / parent.key(spec)
                    receipt = parent.read(path / "receipt.json")
                    require(receipt["run"] == spec and receipt["binary"] == binary, "receipt")
                    require(
                        receipt["measurements"] == parent.digest(path / "measurements.jsonl")
                        and receipt["compressed"] == parent.digest(path / "decisions.jsonl.zst"),
                        "run digest",
                    )
                    results = receipt["results"]
                    require([r["step"] for r in results] == spec["targets"], "reduction coverage")
                    panel[task, seed] = series(results)
                    for r in results:
                        if r["moves"]:
                            data[task, arm, seed, r["step"]] = r["moves"]
                            if r["step"] == spec["targets"][-1]:
                                data[task, arm, seed, "final"] = r["moves"]
                        for v, views in r["counts"].items():
                            for view, counts in views.items():
                                tables["counts"].append(
                                    dict(
                                        group=group,
                                        task=task,
                                        arm=arm,
                                        seed=seed,
                                        step=r["step"],
                                        valuation=v,
                                        view=view,
                                        **counts,
                                    )
                                )
            for task in [*members, "group"]:
                tasks = members if task == "group" else [task]
                for step in steps(tasks):
                    meta = {"group": group, "task": task, "arm": arm, "step": step}
                    summarize(tables, meta, *collect(panel, tasks, step))
    tables["predictions"] = list(predictions(tables["parts"]))
    tables["reproduction"] = parent.read(ROOT / "reproduction.json")
    legacy_tables(data, tables)
    folder.mkdir()
    for name, rows in tables.items():
        write(folder / f"{name}.csv", rows)
    from charts import draw

    draw(folder, tables)

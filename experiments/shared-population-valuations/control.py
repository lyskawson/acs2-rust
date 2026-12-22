import json
from collections import defaultdict
from statistics import mean

from protocols import (
    CONFIG,
    NAMES,
    SEEDS,
    VALUES,
    accessible,
    digest,
    distances,
    exclusions,
    goals,
    key,
    read,
    require,
    runs,
    universe,
)
from analysis import write
from contrasts import p5
from forecast import forecasts, from_forecast, encode

VIEWS = ("all", "test")


def eligibility(task, goal, cap, view):
    candidates = set(distances(task, goal))
    if view == "test":
        candidates &= {s for s, g in universe(task, "test") if g == goal}
    return candidates - exclusions(task, goal, cap).keys()


def scores(task, g, cap, view, values):
    starts = eligibility(task, g, cap, view)
    result = dict(eligible=len(starts))
    label = "extended" if cap == 100 else "L"
    for v in VALUES:
        records = values[v][label]["starts"]
        kept = [x["success"] for x in records if tuple(x["start"]) in starts]
        require(len(kept) == len(starts), "filtered starts")
        result[v] = mean(kept) if kept else None
    require(result["shared"] == result["goal"], "control mismatch")
    return result


def metadata(t):
    return dict(task=t, maze=NAMES[t], group=CONFIG[t]["group"])


def geometry_tables(out):
    for task, c in CONFIG.items():
        labels = metadata(task)
        for s, g in sorted(universe(task, "test")):
            cells, perceptions = accessible(task, g)
            out["trainability"].append(
                dict(**labels, start=s, goal=g, by_cell=s in cells, by_perception=s in perceptions)
            )
        for g in goals(task):
            for cap in (c["cap"], 100):
                for s, reason in sorted(exclusions(task, g, cap).items()):
                    out["exclusions"].append(
                        dict(
                            **labels,
                            start=s,
                            goal=g,
                            cap=cap,
                            test=(s, g) in universe(task, "test"),
                            distance=distances(task, g)[s],
                            reason=reason,
                        )
                    )


def summarize(out, per_goal):
    for task, c in CONFIG.items():
        labels = metadata(task)
        for cap in (c["cap"], 100):
            for view in VIEWS:
                for step in (x for x in c["targets"] if x <= 300000):
                    paired = defaultdict(list)
                    for seed in SEEDS:
                        records = [per_goal[task, g, seed, cap, view, step] for g in goals(task)]
                        eligible = [r for r in records if r["eligible"]]
                        row = dict(**labels, seed=seed, cap=cap, view=view, step=step, goals=len(eligible))
                        for v in VALUES:
                            row[v] = mean(r[v] for r in eligible) if eligible else None
                            paired[v].append(row[v])
                        out["control-seeds"].append(row)
                    row = dict(**labels, cap=cap, view=view, step=step, goals=len(eligible))
                    for v in VALUES:
                        row[v] = mean(paired[v]) if eligible else None
                    out["control-means"].append(row)
                    if view == "all" and cap == c["cap"] and step == 300000:
                        require(len(eligible) == len(goals(task)), "empty primary goal")
                        out["p5"].append(
                            dict(
                                **labels,
                                goals=len(eligible),
                                seeds=len(SEEDS),
                                cap=cap,
                                **p5(task, paired["shared"], paired["observation_goal"]),
                            )
                        )


def generate(root, ledger, outdir):
    out = defaultdict(list)
    geometry_tables(out)
    pilot, controls = runs()
    binary = read(root / "build/binary.json")
    allocations = {
        int(row["JobIDRaw"]): int(row["CPUTimeRAW"])
        for row in ledger["records"]
        if row["State"] == "COMPLETED" and row["ExitCode"] == "0:0"
    }
    pilot_costs, per_goal = {}, {}
    require(
        {p.name for p in (root / "runs").iterdir()} == set(map(key, pilot + controls)), "attempt coverage"
    )
    for r in pilot + controls:
        folder = root / "runs" / key(r)
        receipt = read(folder / "receipt.json")
        source = folder / "measurements.jsonl"
        require(
            receipt["run"] == r
            and receipt["binary"] == binary
            and digest(source) == receipt["sha256"]
            and digest(folder / "decisions.jsonl") == receipt["decisions_sha256"],
            "run receipt",
        )
        task, arm, seed = r["task"], r["arm"], r["seed"]
        job = int(receipt["job"])
        cost = allocations[job]
        usage = receipt["usage"]
        labels = dict(**metadata(task), arm=arm, seed=seed, fixed_goal=r["goal"])
        out["costs"].append(
            dict(
                **labels,
                job=job,
                pack_seconds=cost,
                elapsed=usage["elapsed_seconds"],
                cpu=usage["user_cpu_seconds"] + usage["system_cpu_seconds"],
                rss_kib=usage["peak_rss"],
            )
        )
        if r["goal"] is None:
            pilot_costs[task, arm] = cost
            evidence = read(folder / "identity.json")
            require(
                not evidence["differences"]
                and not evidence["unshared"]
                and evidence["rows"] == len(r["targets"])
                and evidence["pairs"] > 0,
                "archive identity",
            )
            out["identity"].append(dict(**labels, **evidence, decisions=receipt["decisions"]))
        with source.open("rb") as stream:
            for step in r["targets"]:
                row = json.loads(next(stream))
                require(row["assignment"] == r and row["nominal_step"] == step, "checkpoint")
                for name, data in row["values"].items():
                    out["resources"].append(
                        dict(
                            **labels,
                            step=step,
                            valuation=name,
                            rules=row["rules"],
                            cache_cpu=row["cache_cpu"],
                            **{
                                k: data[k]
                                for k in ("entries", "logical_bytes", "update_cpu", "evaluation_cpu")
                            },
                        )
                    )
                if r["goal"] is None:
                    continue
                g = tuple(r["goal"])
                for cap in (r["cap"], 100):
                    for view in VIEWS:
                        values = scores(task, g, cap, view, row["values"])
                        per_goal[task, g, seed, cap, view, step] = values
                        out["control-goals"].append(dict(**labels, step=step, cap=cap, view=view, **values))
            require(not stream.read(1), "excess checkpoint")
    summarize(out, per_goal)
    out["forecast"] = list(forecasts(pilot_costs))
    write(outdir, out)
    (outdir / "plan.json").write_bytes(encode(from_forecast(outdir / "forecast.csv", binary)))

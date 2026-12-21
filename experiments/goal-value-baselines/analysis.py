import csv
import json
import math
import statistics
from collections import defaultdict
from functools import lru_cache
from statistics import mean

from design import (
    A,
    ALL,
    ARCHIVE,
    CONFIG,
    EVIDENCE,
    GROUPS,
    H,
    NAMES,
    PAIR,
    PAIRS,
    Q,
    R,
    RATES,
    REFS,
    ROOT,
    SCORES,
    SEEDS,
    SVL,
    TABLES,
    archive_commit,
    csv_rows,
    digest,
    key,
    old,
    read_rows,
    references,
    require,
    run,
    validate,
)
from continuation import PREFIXES, compare_prefix
from decisions import METRICS, archive_check, decisions
from grid_protocol import T19
from multiplicity import TOLERANCE, at_least, p_value, zero_difference

T4 = 2.7764451051977987
MEASURES = ("primary", "final")
BASES = tuple((a, None) for a in REFS)
ARMS = BASES + TABLES


def arms_for(full):
    return ARMS + ((SVL, None),) if full else ARMS


def interval(xs):
    n = len(xs)
    require(n in (5, 20), "incomplete pairing")
    if all(x is None for x in xs):
        return dict(n=0, mean=None, se=None, low=None, high=None)
    require(all(x is not None and math.isfinite(x) for x in xs), "partial pairing")
    m = mean(xs)
    se = statistics.stdev(xs) / math.sqrt(n)
    if m != 0 and zero_difference(m, se):
        m = 0.0
    w = (T4 if n == 5 else T19) * se
    return dict(n=n, mean=m, se=se, low=m - w, high=m + w)


def sign(ci):
    if zero_difference(ci["mean"], ci["se"]):
        return 0
    return int(ci["low"] > 0) - int(ci["high"] < 0)


def verdict(positive, negative, n):
    if not n:
        return "not assessed"
    if positive and negative:
        return "mixed"
    if 2 * positive >= n:
        return "improves"
    if 2 * negative >= n:
        return "worsens"
    return "no clear effect"


def signed_prediction(ci, direction):
    return {1: "supported", -1: "contradicted", 0: "inconclusive"}[sign(ci) * direction]


def choose(validation, agent, group):
    require(agent in (Q, ALL) and group in GROUPS, "selection group")
    tasks = [t for t, c in CONFIG.items() if c["group"] == group]
    scores = {
        k: mean(mean(validation[t, agent, k, s, "validation"] for s in PAIR) for t in tasks) for k in RATES
    }
    return min(k for k in RATES if max(scores.values()) - scores[k] <= TOLERANCE), scores


def contrasts(stars, group, full=False):
    fixed = (Q, 0.05)
    return {
        1: (fixed, (A, None)),
        2: ((R, None), fixed),
        3: ((R, None), (Q, stars[Q, group])),
        4: ((H, None), (ALL, stars[ALL, group])),
        **({5: ((SVL, None), (A, None)), 6: ((R, None), (SVL, None))} if full else {}),
    }


def common(task):
    return dict(task=task, maze=NAMES[task], group=CONFIG[task]["group"])


def label(agent, alpha):
    return dict(agent=agent, alpha=alpha)


def arms(i, left, right):
    return dict(
        comparison=i,
        left=left[0],
        left_alpha=left[1],
        right=right[0],
        right_alpha=right[1],
        repeats_2=i == 3 and right[1] == 0.05,
    )


def write(out, results):
    out.mkdir(exist_ok=False)
    for name, rows in results.items():
        require(rows, name)
        with (out / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


@lru_cache(None)
def diagnostic_sources():
    inventory = ARCHIVE.parent / "per-pair-diagnostics/stage2/run-inventory.csv"
    rows = csv_rows(inventory, PAIRS)
    return {(r["configuration_id"], int(r["seed"])): r for r in rows if r["arm"] == A}


def archived(task, agent, seed):
    e = references()[task, agent, seed]
    rows = read_rows(e["source"], e["sha256"])
    validate(rows, run(task, agent, None, seed), archive_commit(task, agent))
    if agent == A and old(task) and seed in PAIR:
        item = diagnostic_sources()[CONFIG[task]["id"], seed]
        path = ARCHIVE.parent / "per-pair-diagnostics/study" / item["file"]
        enriched = read_rows(path, item["sha256"])
        require(len(enriched) == len(rows), "diagnostic length")
        from design import identity

        diagnostic_commit = "6bd4aa7ecbec34fd30bead3576869e61788cb025"
        validate(enriched, run(task, A, None, seed), diagnostic_commit, diagnostics=True)
        for x, y in zip(enriched, rows):
            for block, values in x["evaluation_blocks"].items():
                y["evaluation_blocks"][block]["starts"] = values["starts"]
        identity(enriched, rows, diagnostic_commit, archive_commit(task, A), len(rows))
    return rows


def reference_costs():
    data = {}
    for name, sha in [
        ("grid", "70c7ec9469da29f82da43bc8232bde57de0f7d5384df3f484d76c62c80edf88b"),
        ("reference", "e299621409ea0a2575ff1c1c74af38ef7e2e023bae8fb663985f60b1c109b2e5"),
    ]:
        for row in csv_rows(EVIDENCE / (name + "-run-costs.csv"), sha):
            if row.get("state", "COMPLETED") != "COMPLETED" or row["agent"] not in REFS:
                continue
            k = row["task"], row["agent"], int(row["seed"])
            require(k not in data, "duplicate costs")
            data[k] = dict(
                cpu_seconds=float(row["process_cpu_seconds_wait4"]),
                rss_kib=int(row["peak_rss_kib"]),
                allocation_seconds=float(row["allocation_cpu_seconds"]),
            )
    require(len(data) == 1680, "reference costs")
    return data


def cost(row):
    model = row["population_classifiers"] * row["classifier_size_bytes"]
    if row["agent"] == A:
        store = dict(
            stored=row["population_classifiers"],
            ever_updated=None,
            logical_bytes=16 * row["population_classifiers"],
            updates=None,
        )
    elif row["agent"] in (R, H):
        values = row["replay_diagnostics"]["per_goal_rewards"]
        store = dict(
            stored=values["existing_pairs"],
            ever_updated=values["updated_entries"],
            logical_bytes=row["population_logical_bytes"] - model,
            updates=sum(values["reward_updates"].values()),
        )
    else:
        store = row["value_store"]
    return dict(
        **store,
        steps=row["actual_steps"],
        updates_per_step=store["updates"] / row["actual_steps"] if store["updates"] is not None else None,
        rule_bytes=model,
        rules=row["population_classifiers"],
        numerosity=row["population_numerosity"],
        knowledge=row["knowledge"],
    )


def measured(root, r, build):
    part = "list" if r["agent"] == SVL else "scout" if r["seed"] == 42 else "grid"
    if part == "list" and r["seed"] != 42:
        root = root / "stage2"
    elif part == "list" and r["task"] in PREFIXES and (root / "continuation").exists():
        part = "retry"
    path = root / part / key(r)
    receipt = json.loads((path / "receipt.json").read_bytes())
    intent = json.loads((path / "intent.json").read_bytes())
    require(
        receipt["run"] == intent["run"] == r
        and receipt["binary"] == build
        and receipt["usage"] == json.loads((path / "resources.json").read_bytes()),
        "receipt identity",
    )
    rows = read_rows(path / "rows.jsonl", receipt["sha256"])
    validate(rows, r, build["commit"])
    if part == "retry":
        require(
            compare_prefix(root, r, rows) == json.loads((path / "prefix-identity.json").read_bytes()),
            "retry drift",
        )
    u = receipt["usage"]
    require(u["peak_rss_unit"] == "kib", "memory unit")
    return rows, dict(
        cpu_seconds=u["user_cpu_seconds"] + u["system_cpu_seconds"],
        rss_kib=u["peak_rss"],
        elapsed_seconds=u["elapsed_seconds"],
        job=receipt["job"],
    )


def collect(root, results, full=False):
    costs = reference_costs()
    build = json.loads((root / "build/binary.json").read_bytes())
    require(digest(root / "build/acs2-measure") == build["sha256"], "binary changed")
    expected = {
        (x["task"], x["arm"], int(x["seed"])): x
        for x in csv_rows(ARCHIVE / "registered-analysis/seed-scores.csv", SCORES)
        if x["arm"] in REFS
    }
    require(len(expected) == 1680, "reference scores")
    validation, scores, curves, moves, final_cost = {}, {}, {}, {}, {}
    for t, c in CONFIG.items():
        for agent, k in (*ARMS, (SVL, None)):
            for seed in SEEDS[:1] if agent == SVL and not full else SEEDS:
                r = run(t, agent, k, seed)
                info = dict(**common(t), **label(agent, k), seed=seed)
                if agent in REFS:
                    rows = archived(t, agent, seed)
                    resources = costs[t, agent, seed]
                else:
                    rows, resources = measured(root, r, build)
                for x in rows:
                    point = x["nominal_step"]
                    meta = dict(**info, step=point, final=point == c["targets"][-1])
                    store = cost(x)
                    results["stores"].append(dict(**meta, **store))
                    if agent == SVL and not full:
                        continue
                    blocks = x["evaluation_blocks"]
                    curves[t, agent, k, seed, point] = blocks["test"]["success"]
                    if seed in PAIR or k == 0.05 or agent == SVL:
                        first = decisions(t, blocks)
                        moves[t, agent, k, seed, point] = first
                        results["decisions"].append(dict(**meta, **first))
                    if agent not in REFS:
                        z = x["test_caps"]["extended"]
                        results["cap100"].append(
                            dict(
                                **meta,
                                success=z["success"],
                                steps=z["mean_steps"],
                                shortest=z["mean_shortest_path"],
                                ratio=z["mean_steps_over_shortest"],
                            )
                        )
                final_cost[t, agent, k, seed] = dict(**cost(rows[-1]), **resources)
                results["run-costs"].append(dict(**info, **final_cost[t, agent, k, seed]))
                if agent == SVL and not full:
                    continue
                if k and seed in PAIR:
                    validation[t, agent, k, seed, "validation"] = mean(
                        x["evaluation_blocks"]["validation"]["success"] for x in rows
                    )
                vals = [curves[t, agent, k, seed, p] for p in c["targets"]]
                score = dict(primary=mean(vals), final=vals[-1])
                scores[t, agent, k, seed] = score
                results["seed-scores"].append(dict(**info, **score))
                if agent in REFS:
                    record = expected.pop((t, agent, seed))
                    require(
                        record["maze"] == NAMES[t]
                        and record["group"] == c["group"]
                        and all(float(record[m]).hex() == score[m].hex() for m in MEASURES),
                        "archived scores differ",
                    )
    require(not expected, "unused archive rows")
    return validation, scores, curves, moves, final_cost


def time_and_predictions(out, stars, curves, full=False):
    for group in GROUPS:
        tasks = [t for t, c in CONFIG.items() if c["group"] == group]
        for point in sorted({p for t in tasks for p in CONFIG[t]["targets"]}):
            available = [t for t in tasks if point in CONFIG[t]["targets"]]
            for i, (l, r) in contrasts(stars, group, full).items():
                xs = [
                    mean(curves[(t, *l, s, point)] - curves[(t, *r, s, point)] for t in available)
                    for s in SEEDS
                ]
                out["time"].append(
                    dict(group=group, step=point, mazes=len(available), **arms(i, l, r), **interval(xs))
                )
                if group == "no_aliasing" and i == 2 and point in (1000, 3000, 30000, 100000):
                    direction = 1 if point <= 3000 else -1
                    for t in available:
                        ci = interval([curves[(t, *l, s, point)] - curves[(t, *r, s, point)] for s in SEEDS])
                        out["predictions"].append(
                            dict(
                                **common(t),
                                prediction="P2 early" if direction == 1 else "P2 late",
                                step=point,
                                **ci,
                                judgment=signed_prediction(ci, direction),
                            )
                        )
    for pred in sorted({x["prediction"] for x in out["predictions"]}):
        subset = [x for x in out["predictions"] if x["prediction"] == pred]
        for step in ["pooled"] + sorted({x["step"] for x in subset}) if pred.startswith("P2") else ["final"]:
            rows = [x for x in subset if step in ("pooled", "final") or x["step"] == step]
            out["prediction-counts"].append(
                dict(
                    prediction=pred,
                    step=step,
                    **{
                        v: sum(x["judgment"] == v for x in rows)
                        for v in ("supported", "contradicted", "inconclusive")
                    },
                )
            )


def first_intervals(out, stars, moves, full=False):
    for t, c in CONFIG.items():
        for point in c["targets"]:
            for metric in METRICS:
                if metric == "two_cells" and t != "mazema":
                    continue
                meta = dict(**common(t), step=point, metric=metric)
                for a, k in arms_for(full):
                    for seeds in [PAIR, SEEDS] if k == 0.05 or a == SVL else [PAIR]:
                        xs = [moves[t, a, k, s, point][metric] for s in seeds]
                        out["decision-means"].append(
                            dict(**meta, **label(a, k), seeds=len(seeds), **interval(xs))
                        )
                for i, (l, r) in contrasts(stars, c["group"], full).items():
                    xs = []
                    for s in PAIR:
                        x = moves[(t, *l, s, point)][metric]
                        y = moves[(t, *r, s, point)][metric]
                        require((x is None) == (y is None), "case denominator")
                        xs.append(None if x is None else x - y)
                    out["decision-differences"].append(dict(**meta, **arms(i, l, r), **interval(xs)))


def paired(out, stars, scores, costs, full=False):
    for t, c in CONFIG.items():

        def vector(arm, m):
            return [scores[(t, *arm, s)][m] for s in SEEDS]

        for a, k in arms_for(full):
            for m in MEASURES:
                out["sensitivity"].append(
                    dict(**common(t), **label(a, k), measure=m, **interval(vector((a, k), m)))
                )
        if t == "mazema":
            for arm, name in [((Q, 0.05), "Q")] + ([((SVL, None), SVL)] if full else []):
                ci = interval(vector(arm, "final"))
                out["predictions"].append(
                    dict(
                        **common(t),
                        prediction=f"P1 {name} >= 0.95",
                        step=c["targets"][-1],
                        **ci,
                        judgment="supported" if at_least(ci["mean"], 0.95) else "contradicted",
                    )
                )
        for i, (l, r) in contrasts(stars, c["group"], full).items():
            meta = dict(**common(t), **arms(i, l, r))
            if i == 4:
                meta.update(
                    left_updates_per_step=mean(costs[(t, *l, s)]["updates_per_step"] for s in SEEDS),
                    right_updates_per_step=mean(costs[(t, *r, s)]["updates_per_step"] for s in SEEDS),
                )
            for m in MEASURES:
                x, y = vector(l, m), vector(r, m)
                diffs = [a - b for a, b in zip(x, y)]
                ci = interval(diffs)
                ceiling = m == "final" and at_least(min(mean(x), mean(y)), 0.99)
                out["comparisons"].append(
                    dict(
                        **meta,
                        measure=m,
                        left_mean=mean(x),
                        right_mean=mean(y),
                        **ci,
                        sign=sign(ci),
                        p=p_value(ci),
                        ceiling=ceiling,
                    )
                )
                for seed, diff in zip(SEEDS, diffs):
                    out["paired"].append(dict(**meta, measure=m, seed=seed, difference=diff))
                if i in (2, 6) and t == "mazema" and m == "final":
                    out["predictions"].append(
                        dict(
                            **common(t),
                            prediction=f"P1 comparison {i} < 0",
                            step=c["targets"][-1],
                            **ci,
                            judgment=signed_prediction(ci, -1),
                        )
                    )
    for group in GROUPS:
        for i, (l, r) in contrasts(stars, group, full).items():
            for m in MEASURES:
                rows = [
                    x
                    for x in out["comparisons"]
                    if (x["group"], x["comparison"], x["measure"]) == (group, i, m)
                ]
                eligible = [x for x in rows if not x["ceiling"]]
                plus = [x["maze"] for x in eligible if x["sign"] == 1]
                minus = [x["maze"] for x in eligible if x["sign"] == -1]
                meta = dict(
                    group=group,
                    measure=m,
                    **arms(i, l, r),
                    n=len(eligible),
                    positive=len(plus),
                    negative=len(minus),
                    above="|".join(plus),
                    below="|".join(minus),
                    ceilings="|".join(x["maze"] for x in rows if x["ceiling"]),
                    verdict=verdict(len(plus), len(minus), len(eligible)),
                )
                if i == 4:
                    for side in ("left", "right"):
                        field = side + "_updates_per_step"
                        meta[field] = mean(row[field] for row in rows)
                out["verdicts"].append(meta)


def verify_comparisons(rows, scores, stars, full=False):
    expected = {(t, i, m) for t in CONFIG for i in range(1, 7 if full else 5) for m in MEASURES}
    for row in rows:
        t, i, m = row["task"], row["comparison"], row["measure"]
        require((t, i, m) in expected, "duplicate comparison")
        expected.remove((t, i, m))
        group = CONFIG[t]["group"]
        x = stars[Q, group]
        y = stars[ALL, group]
        l, r = [
            ((Q, 0.05), (A, None)),
            ((R, None), (Q, 0.05)),
            ((R, None), (Q, x)),
            ((H, None), (ALL, y)),
            ((SVL, None), (A, None)),
            ((R, None), (SVL, None)),
        ][i - 1]
        require(
            (row["group"], row["left"], row["left_alpha"], row["right"], row["right_alpha"])
            == (group, *l, *r),
            "orientation or rate",
        )
        paired_values = [scores[(t, *l, s)][m] - scores[(t, *r, s)][m] for s in SEEDS]
        check = interval(paired_values)
        require(all(row[k] == v for k, v in check.items()) and sign(check) == row["sign"], "sign or interval")
    require(not expected, "missing comparisons")


def cost_tables(out, costs, full=False):
    for t in CONFIG:
        for a, k in (*ARMS, (SVL, None)):
            rows = [costs[t, a, k, s] for s in (SEEDS[:1] if a == SVL and not full else SEEDS)]
            fields = [
                "updates",
                "updates_per_step",
                "stored",
                "ever_updated",
                "logical_bytes",
                "rule_bytes",
                "rules",
                "numerosity",
                "knowledge",
                "cpu_seconds",
                "rss_kib",
            ]
            out["costs"].append(
                dict(
                    **common(t),
                    **label(a, k),
                    n=len(rows),
                    **{f: mean(x[f] for x in rows) if rows[0][f] is not None else None for f in fields},
                    max_rss_kib=max(x["rss_kib"] for x in rows),
                )
            )
        for a in (R, SVL):
            out["pilot"].append(dict(**common(t), agent=a, seed=42, **costs[t, a, None, 42]))
    grouped = defaultdict(list)
    for x in out["cap100"]:
        grouped[x["task"], x["agent"], x["alpha"], x["step"]].append(x)
    for (t, a, k, p), rows in grouped.items():
        require(len(rows) == 20, "cap test incomplete")
        out["cap100-means"].append(
            dict(
                **common(t),
                **label(a, k),
                step=p,
                **{f: mean(x[f] for x in rows) for f in ("success", "steps", "shortest", "ratio")},
            )
        )


def forecast(costs, allocations):
    plan = []
    for t in CONFIG:
        pilot = costs[t, SVL, None, 42]
        base = costs[t, R, None, 42]["allocation_seconds"]
        measured = allocations[pilot["job"]]
        envelope = max(costs[t, R, None, s]["allocation_seconds"] for s in SEEDS)
        limit = 60 * math.ceil((1.80 * max(measured, measured * envelope / base) + 120) / 60)
        for s in SEEDS[1:]:
            predicted = measured * costs[t, R, None, s]["allocation_seconds"] / base
            plan.append(
                dict(
                    **common(t),
                    agent=SVL,
                    seed=s,
                    cap=CONFIG[t]["cap"],
                    test_cap=100,
                    targets="|".join(map(str, CONFIG[t]["targets"])),
                    pairs=True,
                    pilot_seconds=measured,
                    reference_seconds=base,
                    forecast_seconds=predicted,
                    limit_seconds=limit,
                )
            )
    return plan


def regenerate(root, out, full=False):
    results = defaultdict(list)
    validation, scores, curves, moves, costs = collect(root, results, full)
    stars = {}
    for group in GROUPS:
        for a in (Q, ALL):
            chosen, means = choose(validation, a, group)
            stars[a, group] = chosen
            for k, value in means.items():
                results["rates"].append(
                    dict(group=group, agent=a, alpha=k, validation=value, selected=chosen == k)
                )
    paired(results, stars, scores, costs, full)
    verify_comparisons(results["comparisons"], scores, stars, full)
    time_and_predictions(results, stars, curves, full)
    first_intervals(results, stars, moves, full)
    results["archive-check"] = archive_check(results["decisions"])
    cost_tables(results, costs, full)
    work = root / "continuation" if (root / "continuation").exists() else root
    accounting = json.loads((work / "accounting.json").read_bytes())
    allocations = {
        row["JobIDRaw"]: int(row["CPUTimeRAW"])
        for row in accounting["records"]
        if row["State"] == "COMPLETED"
    }
    results["forecast"] = forecast(costs, allocations)
    if full:
        from results import complete

        complete(results, curves, stars)
    write(out, results)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    regenerate(ROOT, Path(sys.argv[1]))

import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
from xml.etree import ElementTree

from protocols import (
    ARMS,
    CONFIG,
    NAMES,
    PAIR,
    SEEDS,
    VALUES,
    assignment,
    check_identity,
    check_rows,
    digest,
    key,
    read,
    require,
    run,
    runs,
    geometries,
)
from analysis import measured, write
from control import metadata
from contrasts import TABLE, LIST, contrasts
from design import ROOT as BASE, Q, SVL, key as baseline_key
from continuation import PREFIXES
from grid_protocol import load_plan
from grid_statistics import statistics
from grid_views import average_views, decision_view, two_cells, weighted, without_unreachable
from grid_figures import figures

PILOT = "81a7580931094bcb9b0aaefda25aa67a5f8b54a5a0053ba00198a73627a132b1"
REFERENCES = (
    "cc8e645eeebd581b6be4a64dd34dfb60b0277ea63019964bab07bf8447f65a5c",
    "aa118a9b5571459a44bc5428ef0c79f830798f6acf7ad0a19f760ec20adfbe4a",
)


def baselines(t, s, scores, train, build, index, out):
    for agent, alpha, ref in ((Q, 0.05, TABLE), (SVL, None, LIST)):
        r = run(t, agent, alpha, s)
        second = int(agent == SVL and s != 42)
        part = (
            ("retry" if t in PREFIXES and s == 42 else "list")
            if agent == SVL
            else ("scout" if s == 42 else "grid")
        )
        path = part + "/" + baseline_key(r)
        src = BASE / "stage2" if second else BASE
        require(
            digest(src / path / "receipt.json") == index[second][path + "/receipt.json"]
            and read(src / path / "receipt.json")["sha256"] == index[second][path + "/rows.jsonl"],
            "reference digest",
        )
        rows, _ = measured(BASE, r, build)
        out["references"].append(
            dict(
                **metadata(t),
                seed=s,
                agent=agent,
                alpha=alpha,
                path=str(src / path),
                sha256=index[second][path + "/rows.jsonl"],
            )
        )
        for row in rows:
            p = row["nominal_step"]
            orig = row["evaluation_blocks"]["test"]
            k = (CONFIG[t]["cap"],) + ref
            scores[t, s, p][k] = orig["success"]
            train[t, s, p][k] = weighted(t, orig["starts"], True)
            scores[t, s, p][(100,) + ref] = train[t, s, p][(100,) + ref] = row["test_caps"]["extended"][
                "success"
            ]


def collect(root, work, state, out):
    from reduction import BUILD

    pilot, controls = runs()
    grid = [assignment(t, a, s) for t in CONFIG for a in ARMS for s in SEEDS[1:]]
    for path, expected in [(work, grid), (root, pilot + controls)]:
        require({p.name for p in (path / "runs").iterdir()} == set(map(key, expected)), "run coverage")
    members = load_plan(root / "delivery/sha256.json", PILOT)["members"]
    index = [
        load_plan(d / "delivery/sha256.json", sha)["members"]
        for d, sha in zip((BASE, BASE / "stage2"), REFERENCES)
    ]
    build = load_plan(BASE / "build/binary.json", index[0]["build/binary.json"])
    jobs = {
        x["JobIDRaw"]: int(x["CPUTimeRAW"])
        for x in state["records"]
        if x["State"] == "COMPLETED" and x["ExitCode"] == "0:0"
    }
    scores, train = defaultdict(dict), defaultdict(dict)
    for t, c in CONFIG.items():
        for s in SEEDS:
            baselines(t, s, scores, train, build, index, out)
            for a in ARMS:
                r = assignment(t, a, s)
                rel = "runs/" + key(r)
                folder = (root if s == 42 else work) / rel
                if s == 42:
                    for f in ("identity.json", "receipt.json", "measurements.jsonl", "decisions.jsonl"):
                        require(digest(folder / f) == members[rel + "/" + f], "pilot changed")
                receipt = read(folder / "receipt.json")
                evidence = read(folder / "identity.json")
                path = folder / "measurements.jsonl"
                dec = folder / "decisions.jsonl"
                require(
                    receipt["run"] == r
                    and receipt["binary"] == BUILD
                    and receipt["sha256"] == digest(path)
                    and receipt["decisions_sha256"] == digest(dec)
                    and receipt["usage"] == read(folder / "resources.json"),
                    "measurement evidence",
                )
                check_identity(evidence, r)
                with path.open("rb") as f:
                    rows = [json.loads(line) for line in f]
                require(check_rows(rows, r, BUILD["commit"]) == evidence, "archive mismatch")
                meta = dict(**metadata(t), arm=a, seed=s)
                u = receipt["usage"]
                job = str(receipt["job"])
                out["identity"].append(dict(**meta, **evidence, decisions=receipt["decisions"]))
                out["costs"].append(dict(**meta, job=job, pack_seconds=jobs[job], **u))
                for x in rows:
                    p = x["nominal_step"]
                    for v in VALUES:
                        data = x["values"][v]
                        k = (c["cap"], a, v)
                        scores[t, s, p][k] = data["L"]["success"]
                        train[t, s, p][k] = weighted(t, data["L"]["starts"])
                        scores[t, s, p][100, a, v] = train[t, s, p][100, a, v] = data["extended"]["success"]
                        fields = {
                            k: data[k] for k in ("entries", "logical_bytes", "update_cpu", "evaluation_cpu")
                        }
                        out["resources"].append(
                            dict(
                                **meta,
                                step=p,
                                valuation=v,
                                rules=x["rules"],
                                cache_cpu=x["cache_cpu"],
                                joint_peak_rss_kib=u["peak_rss"],
                                **fields,
                            )
                        )
                        if t == "mazema":
                            solved = two_cells(data)
                            out["two-cells-seed"].append(
                                dict(**meta, step=p, valuation=v, solved=solved, share=solved / 11)
                            )
                if s in PAIR:
                    decision_view(out, dec, r)
                else:
                    require(dec.stat().st_size == 0, "unexpected decisions")
    average_views(out)
    without_unreachable(out, root, members)
    return scores, train


def generate(root, work, state, dst):
    out = defaultdict(list)
    scores, train = collect(root, work, state, out)
    statistics(scores, train, out)
    write(dst, {k: v for k, v in out.items() if k != "zero-variance" or v})
    if not out["zero-variance"]:
        with (dst / "intervals.csv").open() as f:
            (dst / "zero-variance.csv").write_text(f.readline())
    figures(dst / "figures", out["curves"])


def check_outputs(dst):
    def rows(name):
        with (dst / (name + ".csv")).open(newline="") as f:
            yield from csv.DictReader(f)

    expected = {
        (view, t, a, str(i), m): (str(cap), "/".join(l), "/".join(r))
        for view in ("all", "trainable")
        for t in CONFIG
        for i, a, cap, l, r in contrasts(t)
        if view == "all" or i <= 5
        for m in ("primary", "final")
    }
    zeros = []
    for x in rows("intervals"):
        k = tuple(x[f] for f in ("view", "task", "arm", "comparison", "measure"))
        require(
            expected.pop(k) == (x["cap"], x["left"], x["right"])
            and x["group"] == CONFIG[x["task"]]["group"]
            and x["maze"] == NAMES[x["task"]]
            and x["n"] == "20"
            and abs(float(x["left_mean"]) - float(x["right_mean"]) - float(x["raw_mean"])) <= 1e-12
            and int(x["sign"]) == int(float(x["low"]) > 0) - int(float(x["high"]) < 0),
            "interval labels or sign",
        )
        if x["view"] == "all" and float(x["se"]) == 0:
            zeros.append(x)
    require(not expected and zeros == list(rows("zero-variance")), "zero variance or interval coverage")
    expected_counts = {
        "groups": 96,
        "parts": 16,
        "predictions": 4,
        "identity": 1120,
        "references": 1120,
        "costs": 1120,
        "resources": 45000,
        "paired": 26880,
        "moves": 1008,
        "moves-seed": 5040,
        "two-cells": 80,
        "two-cells-seed": 1600,
        "curves": 4500,
        "post-hoc-control-100": 336,
        "resource-totals": 10,
        "holm": 1,
        "decomposition": 1,
        "separating-goals": 4,
    }
    for name, n in expected_counts.items():
        require(sum(1 for _ in rows(name)) == n, "row count " + name)
    require(
        sum(int(x["decisions"]) for x in rows("identity"))
        == sum(
            len(g["walkable_cells"]) * (len(g["walkable_cells"]) - 1) * 8 * 30
            for t, g in geometries().items()
            if t in CONFIG
        ),
        "decisions count",
    )
    require(
        len(list(rows("time")))
        == sum(
            len(set(p for c in CONFIG.values() if c["group"] == g for p in c["targets"]))
            for g in ("no_aliasing", "aliasing")
        )
        * 24,
        "checkpoint comparisons",
    )
    for t in CONFIG:
        svg = ElementTree.parse(dst / "figures" / (t + ".svg"))
        require(len(svg.findall(".//{*}polyline")) == 20, "figure curves")
    return {str(p.relative_to(dst)): digest(p) for p in dst.rglob("*") if p.is_file()}


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(len(check_outputs(Path(sys.argv[1]))), "outputs checked")
    else:
        root, work, dst = map(Path, sys.argv[1:])
        generate(root, work, read(work / "accounting.json"), dst)
        require(check_outputs(work / "tables") == check_outputs(dst), "different tables")

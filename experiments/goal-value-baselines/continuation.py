import json

from design import digest, identity, key, load_plan, read_rows, require, runs

BUILD_ID = dict(
    commit="f02b8fbadb7255314762b9ef590161890b3626fa",
    sha256="219f508d1ee58ff4634b02fbb990398b31cefa7dfd39c0751ff7c6a04b711b02",
)
PREFIXES = {
    "mazee1_alcs": (7, "ca8ffa3c91bdbeecedfdb271008ac3957ed265e5328998644b6f02c6da5ee3f0"),
    "mazee2_alcs": (6, "e2b620ff567f96fa8ad31ca7adfa9c49d9c267f2512f00872f41c75e37c4dc53"),
    "mazee3_alcs": (4, "4cc24e6f1bec2a25112fba10ae09e81a61d2bb133fc4c4943df52c6152b14238"),
}
OLD_LEDGER = "9e217f3044af6506f425371d03ee3ec878820546fb409d1b8fcbc3b1982b9a49"
OLD_STOP = "3d718051e8d8f2323e4ea17c27232b62eff062ec8a74a090dfdce6105641e945"
OLD_GRID = "2b91cfb7fae4b8f3b73a8b54ef234b02835e4edfe6be6718dd2cfc70651af97a"


def retries():
    return [r for r in runs("list") if r["task"] in PREFIXES]


def prior_charge(prior, current):
    def records(s):
        return {(r["JobID"], r["JobIDRaw"], r["State"], r["ExitCode"], r["CPUTimeRAW"]) for r in s["records"]}

    require(
        not prior["pending"]
        and prior["reserved_seconds"] == 0
        and prior["spent_seconds"] == 2602
        and {x["JobIDRaw"] for x in prior["failed"]} == {"6654303", "6654304", "6654305"}
        and len(records(prior)) == len(prior["records"]) == 66
        and records(prior) == records(current),
        "prior allocation drift",
    )
    return prior["spent_seconds"]


def verify_stopped(root):
    require(
        digest(root / "STOP.json") == OLD_STOP
        and digest(root / "accounting.json") == OLD_LEDGER
        and digest(root / "build/acs2-measure") == BUILD_ID["sha256"]
        and json.loads((root / "build/binary.json").read_bytes()) == BUILD_ID,
        "prior build or STOP drift",
    )
    require(not (root / "submissions/grid.json").exists(), "grid already submitted")
    for part in ("identity", "scout", "list"):
        expected = {key(r) for r in runs(part) if part != "list" or r not in retries()}
        receipts = {p.parent.name for p in (root / part).glob("*/receipt.json")}
        require(receipts == expected, "unexpected completed set")
    for r in retries():
        n, sha = PREFIXES[r["task"]]
        require(len(read_rows(root / "list" / key(r) / "rows.jsonl", sha)) == n, "stopped prefix")


def compare_prefix(root, r, rows):
    n, sha = PREFIXES[r["task"]]
    original = read_rows(root / "list" / key(r) / "rows.jsonl", sha)
    check = identity(rows[:n], original, BUILD_ID["commit"], BUILD_ID["commit"], n)
    require(not check["unshared"], "retry keys differ")
    return dict(check, sha256=sha)


def validate_grid(root, item):
    original = load_plan(root / "assignments/grid.json", OLD_GRID)
    for k in ("runs", "limit", "registration", "memory"):
        require(item[k] == original[k], "registered table packing changed")


def merge_ledger(prior, state):
    all_rows = prior["records"] + state["records"]
    require(len({x["JobIDRaw"] for x in all_rows}) == len(all_rows), "duplicate allocation")
    return dict(
        state,
        records=all_rows,
        spent_seconds=state["spent_seconds"] + prior["spent_seconds"],
        stopped_attempts=prior["failed"],
        prior_raw=prior["raw"],
    )

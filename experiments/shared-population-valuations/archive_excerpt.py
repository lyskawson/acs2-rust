import gzip
import json
import sys
from pathlib import Path

from protocols import A, ARMS, CONFIG, diagnostic_sources, digest, old, references, require
from design import ARCHIVE, PAIR


def excerpt():
    def first(path, sha):
        require(digest(path) == sha, "archive checksum")
        with path.open("rb") as f:
            row = json.loads(next(f))
        require(row["nominal_step"] == 1000, "excerpt first checkpoint")
        return dict(source=str(path.relative_to(ARCHIVE.parent)), sha256=sha, row=row)

    for t in ("mazema", "cassandra4x4_alcs"):
        for s in (43, 47):
            for a in ARMS.values():
                e = references()[t, a, s]
                yield first(Path(e["source"]), e["sha256"])
                if old(t) and a == A and s in PAIR:
                    item = diagnostic_sources()[CONFIG[t]["id"], s]
                    path = ARCHIVE.parent / "per-pair-diagnostics/study" / item["file"]
                    yield dict(first(path, item["sha256"]), supplement=item)


if __name__ == "__main__":
    data = json.dumps(list(excerpt()), sort_keys=True, separators=(",", ":")).encode()
    sys.stdout.buffer.write(gzip.compress(data, mtime=0))

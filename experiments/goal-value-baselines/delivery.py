import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

from design import digest, require


def seal(root):
    delivery = root / "delivery"
    delivery.mkdir()
    entries = sorted(p for p in root.rglob("*") if delivery not in p.parents and p.is_file())
    manifest = {str(p.relative_to(root)): digest(p) for p in entries}
    require(manifest and not any(p.is_symlink() for p in entries), "invalid member")
    archive = delivery / "results.tar.zst"
    with archive.open("xb") as target:
        with subprocess.Popen(["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=target) as z:
            with tarfile.open(mode="w|", fileobj=z.stdin) as tar:
                for p, name in zip(entries, manifest):
                    tar.add(p, arcname=name, recursive=False)
            z.stdin.close()
            require(z.wait() == 0, "compression failure")
    receipt = dict(members=manifest, archive=digest(archive))
    path = delivery / "sha256.json"
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return digest(path)


def verify(delivery, sha, out=None):
    path = delivery / "sha256.json"
    require(digest(path) == sha, "manifest hash")
    receipt = json.loads(path.read_bytes())
    archive = delivery / "results.tar.zst"
    require(digest(archive) == receipt["archive"], "archive hash")
    members = receipt["members"].copy()
    require(bool(members), "empty delivery")
    with subprocess.Popen(["zstd", "-qdc", str(archive)], stdout=subprocess.PIPE) as z:
        with tarfile.open(mode="r|", fileobj=z.stdout) as tar:
            for member in tar:
                name = member.name
                rel = Path(name)
                require(
                    member.isfile()
                    and name in members
                    and not rel.is_absolute()
                    and ".." not in rel.parts
                    and str(rel) == name,
                    "unexpected or duplicate member",
                )
                h = hashlib.sha256()
                src = tar.extractfile(member)
                copy = out is not None and (
                    rel.parts[0] == "tables" or name == "accounting.json" or name.endswith("/identity.json")
                )
                handle = None
                if copy:
                    dest = out / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    handle = dest.open("xb")
                try:
                    for part in iter(lambda: src.read(1 << 20), b""):
                        h.update(part)
                        if handle:
                            handle.write(part)
                finally:
                    if handle:
                        handle.close()
                require(h.hexdigest() == members.pop(name), f"member digest differs {name}")
        while z.stdout.read(1 << 20):
            pass
        require(z.wait() == 0 and not members, "incomplete delivery")
    return dict(verified=True, manifest=sha, members=len(receipt["members"]), archive=receipt["archive"])


if __name__ == "__main__":
    args = sys.argv[1:]
    result = verify(Path(args[0]), args[1], Path(args[2]) if len(args) == 3 else None)
    print(json.dumps(result, sort_keys=True))

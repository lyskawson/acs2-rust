import argparse
from pathlib import Path, PurePosixPath
from hashlib import sha256
import gzip
import shutil
import sys
import tarfile

def manifest(root):
    paths = {}
    for line in (root / 'cluster-sha256.txt').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = PurePosixPath(name)
        if len(digest) != 64 or not name.startswith('./') or path.is_absolute() or '..' in path.parts or path in paths:
            raise ValueError(f'Invalid checksum row: {line}')
        paths[path] = digest
    return paths


def open_artifact(path):
    if path.is_file():
        return path.open('rb')
    return gzip.open(path.with_name(path.name + '.gz'), 'rb')


def artifact_digest(path):
    with open_artifact(path) as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    digest = sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def missing(root, paths):
    return {path for path in paths if not ((root / path).is_file() or root.joinpath(path).with_name(path.name + '.gz').is_file())}


def receive(root, paths, stream):
    received = set()
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path not in paths or path in received:
                raise ValueError(f'Unexpected file: {member.name}')
            target = root / path
            compressed = member.size >= 64 * 1024
            if compressed:
                target = target.with_name(target.name + '.gz')
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.part')
            opener = gzip.open if compressed else open
            with archive.extractfile(member) as source, opener(temporary, 'wb', **({'compresslevel': 1} if compressed else {})) as sink:
                shutil.copyfileobj(source, sink)
            read_back = gzip.open if compressed else open
            with read_back(temporary, 'rb') as stream:
                if sha256_stream(stream) != paths[path]:
                    raise ValueError(f'Corrupted transfer: {path}')
            temporary.rename(target)
            received.add(path)
    print(f'{len(received)} transferred files verified')


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--grid', required=True, type=Path)
    parser.add_argument('action', choices=('list', 'receive', 'verify'))
    args = parser.parse_args(argv)
    paths = manifest(args.grid)
    if args.action == 'list':
        sys.stdout.buffer.write(b''.join(f'./{path}\0'.encode() for path in sorted(missing(args.grid, paths))))
    elif args.action == 'receive':
        receive(args.grid, paths, sys.stdin.buffer)
    else:
        for path, digest in paths.items():
            if artifact_digest(args.grid / path) != digest:
                raise ValueError(f'Incorrect cluster copy: {path}')
        print(f'{len(paths)} files verified against the cluster manifest')


if __name__ == '__main__':
    main()

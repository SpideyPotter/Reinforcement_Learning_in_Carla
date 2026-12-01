"""Build, verify and restore the local project evidence without changing originals.

Python 3.12 stdlib only. Run from any directory. ZIP members are content-addressed;
manifest paths restore the original directory tree, including duplicate files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'large_artifacts' / 'carla-2026-12-01'
SOURCES = [
    'PythonAPI/learning/artifacts', 'recordings',
    'PythonAPI/examples/_out', 'PythonAPI/examples/pedal_dataset',
    'PRJ_IV-excluded-camera-examples', 'outputs', 'docu',
    'PythonAPI/carla/dist', 'sim_controller/.pio/libdeps',
]
SKIP = {'__pycache__', '.git', '.pytest_cache'}


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    records, blobs, archives = [], {}, []
    archive = None
    raw_bytes = 0
    try:
        for source in SOURCES:
            base = ROOT / source
            if not base.exists():
                print('Absent source:', source, flush=True)
                continue
            for path in sorted(base.rglob('*')):
                if not path.is_file() or any(p in SKIP for p in path.relative_to(base).parts):
                    continue
                before = path.stat()
                digest = sha(path)
                if digest not in blobs:
                    # Bound each archive to about 1 GiB uncompressed. A single large
                    # file stays intact; ZIP64 handles it. Originals stay in place.
                    if archive is None or raw_bytes >= 1024**3:
                        if archive:
                            archive.close()
                        name = f'payload-{len(archives)+1:03d}.zip'
                        archives.append(name)
                        archive = zipfile.ZipFile(folder / name, 'w', zipfile.ZIP_DEFLATED,
                                                  compresslevel=1, allowZip64=True)
                        raw_bytes = 0
                        print('Writing', name, flush=True)
                    archive.write(path, digest)
                    raw_bytes += before.st_size
                    blobs[digest] = archives[-1]
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError(f'Source changed during packaging: {path}')
                records.append(dict(path=path.relative_to(ROOT).as_posix(),
                                    bytes=before.st_size, sha256=digest, archive=blobs[digest]))
            print('Packaged', source, flush=True)
    finally:
        if archive:
            archive.close()
    manifest = dict(format=1, original_root=str(ROOT), sources=SOURCES, files=records,
                    archives=[dict(name=n, bytes=(folder/n).stat().st_size,
                                   sha256=sha(folder/n)) for n in archives])
    write_json(folder / 'manifest.json', manifest)
    (folder / 'SHA256SUMS.txt').write_text(''.join(
        f'{sha(p)}  {p.name}\n' for p in sorted(folder.iterdir()) if p.is_file()), encoding='utf-8')
    print('Built', len(records), 'paths;', len(blobs), 'unique payloads', flush=True)


def safe_destination(root, relative):
    dest = (root / relative).resolve()
    if not dest.is_relative_to(root.resolve()) or dest == root.resolve():
        raise ValueError(f'Unsafe manifest path: {relative}')
    return dest


def verify(folder, destination=None):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    sums = (folder / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in sums:
        expected, name = line.split('  ', 1)
        if sha(safe_destination(folder, name)) != expected:
            raise RuntimeError(f'Checksum failed: {name}')
    verified = set()
    for entry in manifest['archives']:
        path = safe_destination(folder, entry['name'])
        if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise RuntimeError(f'Archive checksum failed: {path}')
        with zipfile.ZipFile(path) as archive:
            for row in (r for r in manifest['files'] if r['archive'] == entry['name']):
                digest = row['sha256']
                info = archive.getinfo(digest)
                if info.file_size != row['bytes']:
                    raise RuntimeError(f'Size mismatch: {row["path"]}')
                if digest not in verified:
                    with archive.open(digest) as handle:
                        if hashlib.file_digest(handle, 'sha256').hexdigest() != digest:
                            raise RuntimeError(f'Payload checksum failed: {digest}')
                    verified.add(digest)
                if destination is not None:
                    dest = safe_destination(destination, row['path'])
                    if dest.exists():
                        if sha(dest) != digest:
                            raise FileExistsError(f'Refusing to replace different file: {dest}')
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        temp = dest.with_name(dest.name + '.restore-partial')
                        with archive.open(digest) as source, temp.open('xb') as target:
                            shutil.copyfileobj(source, target)
                        if sha(temp) != digest:
                            raise RuntimeError(f'Restored checksum mismatch: {temp}')
                        temp.replace(dest)
        print('Verified' if destination is None else 'Restored', entry['name'], flush=True)
    result = dict(files=len(manifest['files']), unique_payloads=len(verified), complete=True)
    if destination is None:
        write_json(folder / 'verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'verify', 'restore'])
    parser.add_argument('--folder', type=Path, default=DEFAULT)
    parser.add_argument('--root', type=Path, help='Clone root for restore')
    args = parser.parse_args()
    if args.action == 'build':
        build(args.folder)
    elif args.action == 'verify':
        verify(args.folder)
    else:
        if args.root is None:
            parser.error('restore requires --root pointing to your clone')
        verify(args.folder, args.root)

"""Download, checksum and optionally extract the versioned research data.

Python standard library only. Existing matching files are reused. Source data are
never executed by this utility. Extracts split ZIPs without a second joined copy.
"""
from pathlib import Path
import argparse, hashlib, io, json, os, shutil, urllib.request, zipfile

RELEASE = 'https://github.com/YimLiu626/equilibrium-coupled-neural-surrogates/releases/download/v1.0.0/'

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

class JoinedFiles(io.RawIOBase):
    """Read a binary split archive as one seekable stream."""
    def __init__(self, paths):
        self.streams = [p.open('rb') for p in paths]
        self.lengths = [p.stat().st_size for p in paths]
        self.position = 0
        self.total = sum(self.lengths)
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        new = offset if whence == 0 else self.position + offset if whence == 1 else self.total + offset
        if new < 0: raise ValueError('Negative seek')
        self.position = new
        return new
    def read(self, size=-1):
        left = max(0, self.total - self.position)
        if size >= 0: left = min(left, size)
        blocks = []; start = 0
        for stream, length in zip(self.streams, self.lengths):
            if left and start <= self.position < start + length:
                stream.seek(self.position - start)
                block = stream.read(min(left, start + length - self.position))
                blocks.append(block); self.position += len(block); left -= len(block)
            start += length
        return b''.join(blocks)
    def close(self):
        for stream in self.streams: stream.close()
        super().close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', action='append', help='Asset group; repeat as needed. Default: all.')
    parser.add_argument('--destination', type=Path, default=Path('ResearchData'))
    parser.add_argument('--extract', action='store_true', help='Extract after verifying every asset.')
    parser.add_argument('--verify-only', action='store_true', help='Check local assets, without network access.')
    args = parser.parse_args()
    entries = json.loads(Path(__file__).with_name('data_manifest.json').read_text())['assets']
    groups = sorted({a['group'] for a in entries})
    if args.group and not set(args.group) <= set(groups):
        parser.error('Available groups: ' + ', '.join(groups))
    entries = [a for a in entries if not args.group or a['group'] in args.group]
    dest = args.destination.resolve(); dest.mkdir(parents=True, exist_ok=True)
    archives = {}
    for asset in entries:
        path = dest / asset['name']
        valid = path.exists() and path.stat().st_size == asset['bytes'] and sha256(path) == asset['sha256']
        if not valid:
            if args.verify_only: raise ValueError('Missing or changed asset: ' + asset['name'])
            temporary = path.with_name(path.name + '.downloading')
            request = urllib.request.Request(RELEASE + asset['name'], headers={'User-Agent': 'ResearchData-v1.0'})
            with urllib.request.urlopen(request, timeout=180) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source, target, 1024**2)
            if temporary.stat().st_size != asset['bytes'] or sha256(temporary) != asset['sha256']:
                raise ValueError('Checksum mismatch: ' + asset['name'])
            os.replace(temporary, path)
        print('VERIFIED', asset['name'], flush=True)
        archives.setdefault(asset.get('archive', asset['name']), []).append((asset, path))
    if not args.extract: return
    output = dest / 'Extracted'; output.mkdir(exist_ok=True)
    for name, parts in archives.items():
        parts.sort(key=lambda pair: pair[0]['name'])
        expected = parts[0][0].get('parts', 1)
        if len(parts) != expected: raise ValueError('Incomplete split archive: ' + name)
        with JoinedFiles([p for _, p in parts]) as source, zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                target = (output / member.filename).resolve()
                if not target.is_relative_to(output): raise ValueError('Invalid member path')
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError('Symbolic links are not extracted')
            archive.extractall(output)
        print('EXTRACTED', name, flush=True)

if __name__ == '__main__': main()

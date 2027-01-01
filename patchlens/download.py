"""Download MVTec AD category archives from the publisher."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tarfile
import tempfile
import time

import requests

CATEGORIES = ('bottle screw toothbrush metal_nut grid capsule cable carpet hazelnut '
              'leather pill tile transistor wood zipper').split()
BASE = 'https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/'


def fetch(root, category):
    target = root / category
    if (target / '.complete').exists():
        return
    if target.exists():
        raise FileExistsError(f'Refusing to replace {target}')
    url = BASE + category + '.tar.xz'
    print('Downloading', url, flush=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        archive = Path(temp) / 'images.tar.xz'
        folder = Path(temp) / 'unpacked'
        for attempt in range(8):
            try:
                with requests.get(url, stream=True, timeout=(15, 90)) as res:
                    res.raise_for_status()
                    with archive.open('wb') as f:
                        for chunk in res.iter_content(1024*256):
                            f.write(chunk)
                    if archive.stat().st_size != int(res.headers.get('Content-Length', archive.stat().st_size)):
                        raise IOError('Incomplete archive')
                break
            except (OSError, requests.RequestException):
                if attempt == 7:
                    raise
                time.sleep(min(2**attempt, 15))
        with tarfile.open(archive, 'r|xz') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                parts = Path(member.name).parts
                if parts and parts[0] == category:
                    parts = parts[1:]
                if not parts or parts[0] not in ('train', 'test', 'ground_truth'):
                    continue
                dest = folder.joinpath(*parts)
                if not dest.resolve().is_relative_to(folder.resolve()):
                    raise ValueError(member.name)
                if dest.suffix.lower() == '.png':
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, dest.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
        for sub in ('train/good', 'test/good', 'ground_truth'):
            if not any((folder/sub).rglob('*.png')):
                raise ValueError(f'Missing {sub} in {url}')
        (folder/'.complete').write_text(url, encoding='utf8')
        folder.rename(target)
        print('Ready', category, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('categories', nargs='+', choices=CATEGORIES+['all'])
    parser.add_argument('--root', type=Path, default=Path('data/mvtec'))
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    names = CATEGORIES if 'all' in args.categories else list(dict.fromkeys(args.categories))
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda name: fetch(args.root, name), names))

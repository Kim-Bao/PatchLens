import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from .demo import generate
from .model import Encoder, score
from .report import gallery
from .metrics import binary_metrics, calibrate, resize_grid


def files(folder):
    return sorted(p for p in folder.glob('*') if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'})


def read(path):
    with Image.open(path) as image:
        return image.convert('RGB')


def evaluate(args, encoder=None):
    root, out = args.root, args.out
    normal = files(root/'train'/'good')
    random.Random(args.seed).shuffle(normal)
    refs = normal[:args.shots]
    cal = normal[args.shots:args.shots + args.cal]
    tests = [p for folder in sorted((root/'test').glob('*')) for p in files(folder)]
    if args.predict:
        tests = files(args.predict)
        if not tests:
            raise ValueError('No query images')
    elif {p.parent.name == 'good' for p in tests} != {True, False}:
        raise ValueError('Need good and defective test images')
    if len(cal) != args.cal:
        raise ValueError('Need shots + cal normal training images and both good and defective tests')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {out}')
    encoder = encoder or Encoder(args.device, args.weights, args.size)
    if not 1 <= args.k <= encoder.side**2:
        raise ValueError('k outside patch grid')
    out.mkdir(exist_ok=True, parents=True)

    def batches(paths):
        for i in range(0, len(paths), args.batch):
            group = paths[i:i+args.batch]
            yield group, encoder([read(p) for p in group])

    pairs = [features for _, features in batches(refs)]
    if args.shadows:
        for direction in (-1, 1):
            for start in range(0, len(refs), args.batch):
                extra = []
                for path in refs[start:start+args.batch]:
                    image = np.asarray(read(path))
                    gain = np.linspace(.5, 1.0, image.shape[1])[::direction]
                    extra.append(Image.fromarray((image * gain[None, :, None]).astype('uint8')))
                pairs.append(encoder(extra))
    bank = (torch.cat([a for a, _ in pairs]), torch.cat([b for _, b in pairs]).flatten(0, 1))
    del pairs
    calibration, normal_maps = [], []
    for _, f in batches(cal):
        _, values, grids = score(f, bank, args.k)
        calibration.extend(values.tolist())
        normal_maps.extend(resize_grid(g, encoder.side, args.size) for g in grids.cpu().numpy())
    threshold, pixel_threshold = calibrate(calibration, normal_maps, args.pixel_quantile)
    del normal_maps
    (out/'masks').mkdir()
    if args.predict:
        with (out/'predictions.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['image', 'score', 'threshold', 'alert', 'map'])
            for group, features in batches(tests):
                _, values, grids = score(features, bank, args.k)
                for path, value, grid in zip(group, values.tolist(), grids.cpu().numpy()):
                    name = path.name + '.png'
                    relative = np.clip(grid / max(2 * threshold, 1e-8), 0, 1)
                    view = Image.fromarray((relative.reshape(encoder.side, -1)*255).astype('uint8'))
                    view.resize(read(path).size, Image.Resampling.BILINEAR).save(out/name)
                    prediction = resize_grid(grid, encoder.side, args.size) > pixel_threshold
                    Image.fromarray(prediction).resize(read(path).size, Image.Resampling.NEAREST).save(out/'masks'/name)
                    writer.writerow([path.name, value, threshold, int(value > threshold), name])
        return
    rows, masks, maps = [], [], []
    for group, features in batches(tests):
        cls, local, heat = [t.cpu().numpy() for t in score(features, bank, args.k)]
        for path, g, s, h in zip(group, cls, local, heat):
            label = path.parent.name
            mask_path = root/'ground_truth'/label/(path.stem + '_mask.png')
            mask = np.zeros((args.size, args.size), dtype=bool)
            if label != 'good':
                if not mask_path.exists():
                    raise FileNotFoundError(mask_path)
                with Image.open(mask_path) as im:
                    mask = np.array(im.convert('L').resize(mask.shape, Image.Resampling.NEAREST)) > 0
            heatmap = resize_grid(h, encoder.side, args.size)
            predicted = heatmap > pixel_threshold
            dest = out/'masks'/label
            dest.mkdir(exist_ok=True)
            Image.fromarray(predicted).save(dest/(path.name+'.png'))
            counts = binary_metrics(mask, predicted)
            masks.append(mask)
            maps.append(heatmap)
            rows.append(dict(path=path.relative_to(root).as_posix(), label=label,
                             cls=float(g), patch=float(s), flagged=int(s > threshold),
                             **{'pixel_'+key: value for key, value in counts.items()}))
    y = np.array([r['label'] != 'good' for r in rows])
    flags = np.array([r['flagged'] for r in rows])
    stats = {name+'_auc': float(roc_auc_score(y, [r[name] for r in rows]))
             for name in ('cls', 'patch')}
    stats.update(image=binary_metrics(y, flags),
                 pixel=binary_metrics(masks, np.asarray(maps) > pixel_threshold),
                 pixel_threshold=pixel_threshold,
                 pixel_auc=float(roc_auc_score(np.ravel(masks), np.ravel(maps))),
                 threshold=threshold, false_alarms=int(flags[~y].sum()),
                 missed=int((1-flags[y]).sum()), counts={})
    for label in sorted({r['label'] for r in rows}):
        group = [r for r in rows if r['label'] == label]
        stats['counts'][label] = [sum(r['flagged'] for r in group), len(group)]
    config = {key: getattr(args, key) for key in ('shadows', 'size', 'shots', 'cal', 'seed', 'k', 'batch', 'device')}
    config.update(weights=encoder.source, torch=str(torch.__version__),
                  pixel_quantile=args.pixel_quantile, category=root.name)
    for name, paths in [('references', refs), ('calibration', cal)]:
        config[name] = [p.relative_to(root).as_posix() for p in paths]
    with (out/'scores.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/'maps.npz', heatmaps=np.array(maps))
    (out/'metrics.json').write_text(json.dumps(dict(config=config, metrics=stats), indent=2),
                                    encoding='utf8')
    gallery(root, rows, masks, maps, out, threshold, pixel_threshold)
    print(json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser(description='PatchLens | DINOv2 visual inspection')
    parser.add_argument('command', choices=['demo', 'eval', 'benchmark'])
    parser.add_argument('--pixel-quantile', type=float, default=.995)
    parser.add_argument('--categories', nargs='+', help='benchmark only: MVTec AD category names')
    parser.add_argument('--shadows', action='store_true', help='augment normal bank with left/right shading')
    parser.add_argument('--shift', action='store_true', help='demo only: relight test images')
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/default'))
    parser.add_argument('--predict', type=Path, help='eval: score an unlabeled folder instead of tests')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    for name, value in dict(size=224, shots=5, cal=12, seed=42, k=5, batch=4).items():
        parser.add_argument('--'+name, type=int, default=value)
    args = parser.parse_args()
    if min(args.shots, args.cal, args.batch) <= 0:
        parser.error('shots, cal and batch must be positive')
    if args.command == 'demo':
        generate(args.root, args.shift)
    elif args.command == 'benchmark':
        from .benchmark import run
        run(args, evaluate)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()

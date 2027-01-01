"""Evaluate complete MVTec categories and report unweighted category means."""
import csv
from copy import copy
from statistics import mean

from .download import CATEGORIES
from .model import Encoder


def summarize(results, path):
    rows = []
    for name, m in results.items():
        image = m['image']
        rows.append(dict(category=name, images=sum(image[k] for k in ('tp','fp','fn','tn')),
                         image_auc=m['patch_auc'], image_f1=image['f1'],
                         pixel_auc=m['pixel_auc'], pixel_f1=m['pixel']['f1'],
                         pixel_iou=m['pixel']['iou'], false_alarms=image['fp'], missed=image['fn']))
    total = {'category': 'macro'}
    for key in list(rows[0])[1:]:
        values = [row[key] for row in rows]
        total[key] = sum(values) if key in ('images', 'false_alarms', 'missed') else mean(values)
    with path.open('w', newline='', encoding='utf8') as file:
        writer = csv.DictWriter(file, fieldnames=list(total))
        writer.writeheader()
        writer.writerows(rows+[total])


def run(args, evaluate):
    if args.predict or args.shift:
        raise ValueError('benchmark requires labeled data')
    categories = args.categories or CATEGORIES
    if len(set(categories)) != len(categories) or not set(categories).issubset(CATEGORIES):
        raise ValueError('Expected unique MVTec AD categories')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    results = {}
    encoder = Encoder(args.device, args.weights, args.size)
    for name in categories:
        current = copy(args)
        current.root, current.out = args.root/name, args.out/name
        print('Evaluating', name, flush=True)
        results[name] = evaluate(current, encoder)
        summarize(results, args.out/'summary.csv')

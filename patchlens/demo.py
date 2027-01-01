"""Parametric inspection fixture. Each sample is generated from a separate seed."""
from pathlib import Path

import numpy as np
from PIL import Image


def fixture(seed, defect):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-112:112, -112:112]
    x = x - rng.uniform(-4, 4)
    y = y - rng.uniform(-4, 4)
    r = np.hypot(x, y)
    a = np.arctan2(y, x)
    ring = (r < 90) & (r > 37)
    signal = 154 + 30*np.cos(2*a + rng.uniform(-.3, .3)) + 7*np.sin(2*r)
    signal += 26*np.cos(0.24*r) + 12*np.cos(a)
    signal += 38*((r > 86) | (r < 40))
    base = np.where(ring, signal, 28 + y*.05)
    for angle in np.arange(6)*np.pi/3:
        d = np.hypot(x-65*np.cos(angle), y-65*np.sin(angle))
        base[d < 12] = 205
        base[d < 10] = 30
    theta = rng.uniform(-np.pi, np.pi)
    u = x*np.cos(theta) + y*np.sin(theta)
    v = y*np.cos(theta) - x*np.sin(theta)
    geometry = np.random.default_rng([seed, 1])
    mask = np.zeros_like(ring)
    if defect == 'chip':
        mask = ring & (np.hypot(u-91, v) < geometry.uniform(11, 21))
        base[mask] = 29
    elif defect == 'scratch':
        mask = ring & (abs(v-2*np.sin(u*.18)) < geometry.uniform(1.4, 3.4)) & (u > 40)
        base[mask] = 242
    elif defect == 'stain':
        mask = ring & (((u-63)/14)**2 + (v/10)**2 < 1)
        base[mask] *= .35
    elif defect != 'good':
        raise ValueError(defect)
    base += rng.normal(0, 4, r.shape) + rng.uniform(-8, 8)
    rgb = np.clip(base[..., None]*[.91, .98, 1.04], 0, 255).astype('uint8')
    return rgb, mask


def generate(root, shift=False):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Choose an empty directory: {root}')
    groups = [('train', 'good', 20), ('test', 'good', 24),
              ('test', 'chip', 12), ('test', 'scratch', 12), ('test', 'stain', 12)]
    for group, (split, label, count) in enumerate(groups):
        folder = root / split / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            image, mask = fixture(4100 + 100*group + i, label)
            if shift and split == 'test':
                gain = np.linspace(.42, 1.15, image.shape[1])[None, :, None]
                image = (image * gain).clip(0, 255).astype('uint8')
            Image.fromarray(image).save(folder / f'{i:03}.png')
            if label != 'good':
                dest = root / 'ground_truth' / label
                dest.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype('uint8')*255).save(dest / f'{i:03}_mask.png')

"""Inspection contact sheet. All examples share one colour scale."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def gallery(root, rows, masks, maps, out, threshold, pixel_threshold):
    # First sample per class, independent of the prediction.
    picks = {}
    for i, row in enumerate(rows):
        picks.setdefault(row['label'], i)
    canvas = Image.new('RGB', (1110, 122+184*len(picks)), '#101a28')
    draw = ImageDraw.Draw(canvas)
    def label(x, y, text, size=18, color='#d6e1ed'):
        draw.text((x, y), text, fill=color, font=ImageFont.load_default(size=size))
    label(24, 17, 'PatchLens', 34, '#61e2ca')
    label(235, 30, 'DINOv2   /   ViT-S/14     +     cosine nearest neighbour', 17)
    for j, title in enumerate(['INPUT', 'REFERENCE MASK', 'PREDICTED MASK', 'PATCH DISTANCE', 'OVERLAY', 'DECISION']):
        label(24+j*180, 78, title, 14, '#a2b8ce')
    lo, hi = np.percentile(maps, [2, 99.8])
    for line, (name, i) in enumerate(picks.items()):
        y = 108+184*line
        with Image.open(root/rows[i]['path']) as original:
            img = original.convert('RGB').resize((166, 166))
        mask = Image.fromarray(masks[i].astype('uint8')*255).resize(img.size)
        t = np.clip((maps[i]-lo)/max(hi-lo, 1e-8), 0, 1)
        palette = np.array([[16,28,52],[28,83,139],[44,194,176],[255,213,94],[248,70,61]])
        heat = np.stack([np.interp(t, np.linspace(0, 1, 5), col) for col in palette.T], -1)
        heat = Image.fromarray(heat.astype('uint8')).resize(img.size)
        pred = Image.fromarray(maps[i] > pixel_threshold).resize(img.size, Image.Resampling.NEAREST)
        for j, panel in enumerate([img, mask, pred, heat, Image.blend(img, heat, .5)]):
            canvas.paste(panel, (24+180*j, y))
        label(924, y+4, name[:15], 20)
        flag = rows[i]['flagged']
        label(924, y+36, 'ALERT' if flag else 'PASS', 23, '#ff926c' if flag else '#61e2ca')
        label(924, y+76, 'score  %.4f' % rows[i]['patch'])
        label(924, y+103, 'limit   %.4f' % threshold, 16, '#a2b8ce')
        iou = '%.3f' % rows[i]['pixel_iou'] if name != 'good' else 'n/a'
        label(924, y+134, 'IoU     '+iou, 16)
    canvas.save(out/'gallery.png')

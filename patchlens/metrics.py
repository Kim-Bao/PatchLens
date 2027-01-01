"""Fixed-threshold inspection metrics, with defects as the positive class."""
import numpy as np
from PIL import Image


def resize_grid(grid, side, size):
    image = Image.fromarray(grid.reshape(side, side))
    return np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))


def calibrate(scores, maps, quantile):
    """Calibrate image and pixel decisions using only held-out normal images."""
    if not 0 < quantile < 1:
        raise ValueError('pixel quantile must lie in (0, 1)')
    return (float(np.quantile(scores, .95, method='higher')),
            float(np.quantile(maps, quantile, method='higher')))


def binary_metrics(truth, predicted):
    true = np.asarray(truth, dtype=bool)
    pred = np.asarray(predicted, dtype=bool)
    if true.shape != pred.shape or not true.size:
        raise ValueError('Expected non-empty arrays of the same shape')
    tp = int(np.count_nonzero(true & pred))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(true)) - tp
    tn = int(true.size) - tp - fp - fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                f1=2*tp/max(2*tp+fp+fn, 1), iou=tp/max(tp+fp+fn, 1))

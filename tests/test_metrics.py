import unittest

import numpy as np
from sklearn.metrics import f1_score, jaccard_score

from patchlens.metrics import binary_metrics, calibrate


class MetricTests(unittest.TestCase):
    def test_pixel_micro_includes_normal_images(self):
        y = np.array([[1, 1, 0], [0, 0, 0]])
        p = np.array([[1, 0, 0], [1, 1, 0]])
        m = binary_metrics(y, p)
        self.assertEqual((m['tp'], m['fp'], m['fn'], m['tn']), (1, 2, 1, 2))
        self.assertAlmostEqual(m['f1'], f1_score(y.ravel(), p.ravel()))
        self.assertAlmostEqual(m['iou'], jaccard_score(y.ravel(), p.ravel()))

    def test_empty_foreground(self):
        self.assertEqual(binary_metrics([0], [0])['iou'], 0)
        self.assertEqual(binary_metrics([1], [0])['f1'], 0)

    def test_perfect(self):
        self.assertEqual(binary_metrics([0,1], [0,1])['iou'], 1)

    def test_thresholds(self):
        self.assertEqual(calibrate([.1,.2], [[1,2],[3,4]], .5), (.2, 3))
        with self.assertRaises(ValueError):
            calibrate([.1], [.2], 1.1)

    def test_shapes(self):
        with self.assertRaises(ValueError):
            binary_metrics([1,0], [[1,0]])

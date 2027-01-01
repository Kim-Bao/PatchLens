import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from patchlens.demo import fixture, generate
from patchlens.model import distance, score


class InspectionTests(unittest.TestCase):
    def test_chunked_search(self):
        rng = torch.Generator().manual_seed(2)
        query = normalize(torch.randn(11, 16, generator=rng))
        bank = normalize(torch.randn(8200, 16, generator=rng))
        expected = 1 - (query @ bank.T).amax(1)
        torch.testing.assert_close(distance(query, bank, 3), expected)

    def test_top_k(self):
        a = torch.tensor([[1., 0.]])
        patches = torch.tensor([[[1., 0.], [0., 1.], [-1., 0.]]])
        g, local, grid = score((a, patches), (a, a), 2)
        self.assertEqual(g.item(), 0)
        self.assertEqual(local.item(), 1.5)
        self.assertEqual(grid.tolist(), [[0., 1., 2.]])

    def test_empty_bank(self):
        with self.assertRaises(ValueError):
            distance(torch.ones(1, 2), torch.empty(0, 2))

    def test_mask_alignment(self):
        good, blank = fixture(21, 'good')
        self.assertFalse(blank.any())
        for label in ('chip', 'scratch', 'stain'):
            defective, mask = fixture(21, label)
            self.assertTrue(mask.any())
            np.testing.assert_array_equal(good[~mask], defective[~mask])

    def test_shift_only_changes_test(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/'a', Path(folder)/'b'
            generate(a)
            generate(b, shift=True)
            for name in ['train/good/000.png', 'ground_truth/stain/001_mask.png']:
                self.assertEqual((a/name).read_bytes(), (b/name).read_bytes())
            self.assertNotEqual((a/'test/good/001.png').read_bytes(),
                                (b/'test/good/001.png').read_bytes())
            with self.assertRaises(FileExistsError):
                generate(a)

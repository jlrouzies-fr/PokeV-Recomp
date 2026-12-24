import unittest

import numpy as np

from za.material_maps import bake


class MaterialMaps(unittest.TestCase):
    def setUp(self):
        self.h = np.zeros((4, 5), dtype=np.float32)
        self.n = np.full((4, 5, 2), .5, dtype=np.float32)
        self.r = np.full_like(self.h, .7)

    def test_flat_preserves_base(self):
        self.n[..., 0] = .8
        n, r = bake(self.h, self.n, self.r, 2, .5)
        np.testing.assert_allclose(n[..., :2], self.n)
        np.testing.assert_allclose(r[..., 0], self.r)
        self.assertFalse(n[..., 2].any() or r[..., 1:].any())

    def test_edges(self):
        self.h[0, :] = 1
        n, r = bake(self.h, self.n, self.r, 1, 2)
        self.assertEqual(n[-1, 2, 1], .5)
        self.assertGreater(n[1, 2, 1], .5)
        self.assertEqual(r[0, 0, 0], 0)
        self.assertEqual(r[1, 0, 0], 1)
        n, _ = bake(self.h, self.n, self.r, 1, 0, wrap=True, flip_y=True)
        self.assertGreater(n[-1, 2, 1], .5)
        self.assertLess(n[1, 2, 1], .5)

    def test_steep_normals(self):
        self.h[:, 2] = 1
        self.n[0, 0] = 1
        n, _ = bake(self.h, self.n, self.r, 100, 0)
        self.assertTrue(np.all(np.linalg.norm(n[..., :2]*2-1, axis=-1) <= 1.00001))


if __name__ == '__main__':
    unittest.main()

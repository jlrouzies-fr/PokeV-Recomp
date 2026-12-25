import unittest

import numpy as np

from za.ground_blend import blend, coverage


class GroundBlend(unittest.TestCase):
    def test_feather(self):
        height = np.zeros((7, 9), dtype=np.float32)
        height[3, 4] = 1
        w = coverage(height, .2, 2)
        self.assertEqual(w[3, 4], 1)
        self.assertEqual(w[3, 5], .5)
        self.assertEqual(w[3, 6], 0)
        self.assertGreater(w[4, 5], 0)
        self.assertLess(w[4, 5], .5)
        a = np.ones((7, 9, 3), dtype=np.float32)
        b = a * .25
        result = blend(a, b, w)
        np.testing.assert_array_equal(result[w == 0], b[w == 0])
        np.testing.assert_array_equal(result[w == 1], a[w == 1])
        np.testing.assert_allclose(result[3, 5], .625)

    def test_rejects_flat_alpha_and_invalid_dimensions(self):
        for h in (np.ones((4, 4)), np.zeros((4, 4))):
            with self.assertRaises(ValueError):
                coverage(h, .2, 5)
        with self.assertRaises(ValueError):
            coverage(np.eye(4), .2, 0)
        with self.assertRaises(ValueError):
            blend(np.ones((4, 4, 3)), np.ones((3, 3, 3)), np.eye(4))


if __name__ == '__main__':
    unittest.main()

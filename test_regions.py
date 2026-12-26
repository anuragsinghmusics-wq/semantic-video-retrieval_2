import unittest
import numpy as np
from regions import fuse


class TestRegions(unittest.TestCase):
    def test_small_object_with_temporal_control(self):
        # Distractor wins globally. Two crops belong to the same true frame.
        full = np.array([[.26, .23, .18]] * 2)
        local = np.array([[.22, .34, .15]] * 2)
        result = fuse(full, local, np.array([0, 1, 1]), [False, True])
        np.testing.assert_array_equal(result.argmax(1), [1, 0])
        np.testing.assert_allclose(result[0], [.26, .296, .18])
        np.testing.assert_array_equal(result[1], full[1])


if __name__ == "__main__":
    unittest.main()

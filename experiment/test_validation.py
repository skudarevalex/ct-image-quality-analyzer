import unittest

import numpy as np

from validation import experiment, measure, phantom, round_trip, summarize


class Checks(unittest.TestCase):
    def test_signed_dicom_round_trip(self):
        image = np.array([[-1024, -1], [0, 3071]])
        np.testing.assert_array_equal(round_trip(image), image)

    def test_ideal_target(self):
        np.testing.assert_allclose(measure(phantom()), [0, 100])

    def test_offset_invariance(self):
        np.testing.assert_allclose(measure(phantom() + 42), measure(phantom()))

    def test_invalid_images(self):
        for image in (np.zeros((127, 128)), np.full((128, 128), np.nan)):
            with self.assertRaises(ValueError):
                measure(image)

    def test_repeatability(self):
        np.testing.assert_array_equal(experiment(3)[0], experiment(3)[0])

    def test_paired_resampling(self):
        a = np.arange(20).reshape(10, 2)
        rows = summarize(np.stack([a, a + 2, a - 4], axis=1))
        np.testing.assert_allclose(rows[1]['noise_hu_change_ci95'], [2, 2])
        np.testing.assert_allclose(rows[2]['recovery_pct_change_ci95'], [-4, -4])


if __name__ == '__main__':
    unittest.main()

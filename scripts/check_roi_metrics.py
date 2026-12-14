"""Check the ROI calculations on deterministic arrays without DICOM files."""

from pathlib import Path
import sys

import numpy as np

# Load the standalone module without importing the optional imaging stack.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "metrics"))
from traditional import calculate_cnr, calculate_noise, calculate_snr


def main():
    background = (0, 0, 3, 3)
    signal = (3, 0, 3, 3)
    # Nine values with mean zero and sample standard deviation one.
    pattern = np.array([[-1, 1, -1], [1, 0, 1], [-1, 1, -1]], dtype=float)
    print("Noise    CNR    SNR")
    for scale in (2, 4):
        image = np.hstack((10 + scale * pattern, 30 + scale * pattern))
        values = (
            calculate_noise(image, background, exclude_outliers=False),
            calculate_cnr(image, signal, background),
            calculate_snr(image, signal),
        )
        np.testing.assert_allclose(values, [scale, 20 / scale, 30 / scale])
        print(f"{values[0]:5.1f}  {values[1]:5.1f}  {values[2]:5.1f}")


if __name__ == "__main__":
    main()

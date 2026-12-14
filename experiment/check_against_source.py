"""Cross-check the original noise implementation against an independent reference."""
import sys
from pathlib import Path

import numpy as np

from validation import experiment, measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'metrics'))
from traditional import calculate_noise


if __name__ == '__main__':
    _, examples = experiment(1)
    for image in examples:
        actual = calculate_noise(image, (54, 28, 20, 20), exclude_outliers=False)
        np.testing.assert_allclose(actual, measure(image)[0], rtol=1e-10)
    print('Noise agrees with the independent reference for all three examples.')

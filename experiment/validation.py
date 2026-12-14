"""Reproducible, paired experiment on synthetic CT-like arrays only."""

import csv
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from pydicom import dcmread, dcmwrite
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from scipy.ndimage import gaussian_filter

SEED = 417
REPEATS = 100
SIGMAS = (0, 0.8, 1.6)
CONTRAST = 60
Y, X = np.indices((128, 128))
SMALL = (X - 80)**2 + (Y - 64)**2 <= 2**2
LARGE = (X - 45)**2 + (Y - 64)**2 <= 12**2
BACKGROUND = (slice(28, 48), slice(54, 74))


def phantom():
    disk = (X - 64)**2 + (Y - 64)**2 <= 55**2
    return np.where(disk, 0, -1000) + CONTRAST * (SMALL | LARGE)


def round_trip(image):
    """Exercise signed pixel storage and HU scaling in a minimal DICOM fixture."""
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    data = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    data.SOPClassUID = CTImageStorage
    data.SOPInstanceUID = generate_uid()
    data.Modality = 'CT'
    data.Rows, data.Columns = image.shape
    data.PhotometricInterpretation = 'MONOCHROME2'
    data.SamplesPerPixel = 1
    data.BitsStored = data.BitsAllocated = 16
    data.HighBit = 15
    data.PixelRepresentation = 1
    data.RescaleSlope, data.RescaleIntercept = 1, -128
    data.PixelData = (image + 128).astype('<i2').tobytes()
    stream = BytesIO()
    dcmwrite(stream, data, enforce_file_format=True)
    stream.seek(0)
    decoded = dcmread(stream)
    return decoded.pixel_array.astype(float) * decoded.RescaleSlope + decoded.RescaleIntercept


def measure(image):
    if image.shape != SMALL.shape or not np.isfinite(image).all():
        raise ValueError('Expected a finite 128 by 128 array')
    bg = image[BACKGROUND]
    recovery = 100 * (image[SMALL].mean() - bg.mean()) / CONTRAST
    return np.array([bg.std(ddof=1), recovery])


def experiment(n=REPEATS, seed=SEED):
    rng = np.random.default_rng(seed)
    truth = phantom()
    scores = np.empty((n, len(SIGMAS), 2))
    examples = []
    for trial in range(n):
        noisy = truth + np.rint(rng.normal(0, 16, truth.shape))
        source = round_trip(noisy)
        np.testing.assert_array_equal(source, noisy)
        for i, sigma in enumerate(SIGMAS):
            filtered = gaussian_filter(source, sigma)
            scores[trial, i] = measure(filtered)
            if trial == 0:
                examples.append(filtered)
    return scores, examples


def summarize(scores):
    """Resample whole trials to preserve pairing across filters and metrics."""
    rng = np.random.default_rng(SEED + 1)
    ids = rng.integers(len(scores), size=(5000, len(scores)))
    means = scores.mean(axis=0)
    draws = scores[ids].mean(axis=1)
    changes = draws - draws[:, :1]
    result = []
    for i, sigma in enumerate(SIGMAS):
        row = {'sigma_px': sigma}
        for j, key in enumerate(('noise_hu', 'recovery_pct')):
            row[key] = float(means[i, j])
            row[key + '_change'] = float(means[i, j] - means[0, j])
            row[key + '_change_ci95'] = np.percentile(changes[:, i, j], [2.5, 97.5]).tolist()
        result.append(row)
    return result


if __name__ == '__main__':
    from report import render

    scores, images = experiment()
    rows = summarize(scores)
    output = Path('results')
    output.mkdir(exist_ok=True)
    with (output / 'trials.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['trial', 'sigma_px', 'noise_hu', 'recovery_pct'])
        for trial, values in enumerate(scores):
            for sigma, pair in zip(SIGMAS, values):
                writer.writerow([trial, sigma, *pair])
    summary = {'seed': SEED, 'repeats': REPEATS, 'conditions': rows}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    render(images, rows, output, REPEATS)
    print('Wrote trials.csv, summary.json, report.pdf and preview.png in results/')

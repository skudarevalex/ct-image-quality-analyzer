# CT image quality analyzer

**Alexey Skudarev** · Medical imaging · Python · DICOM · Quantitative validation

How much small-target contrast survives noise reduction? This repository contains CT image quality tools and a reproducible experiment that checks the original noise calculation against an independent implementation.

[View the one-page report](experiment/report.pdf) · [Inspect the experiment](experiment/validation.py) · [Review the tests](experiment/test_validation.py) · [Download the summary](experiment/summary.json)

## What the simulation shows

Across 100 paired trials, the strongest Gaussian filter reduced mean background noise from **15.8 to 2.8 HU**. At the same time, a small target retained only **42.6%** of its known contrast. Ranking filters by noise alone would miss this trade-off.

![Three synthetic phantom images, measured noise, contrast recovery and paired differences](experiment/preview.png)

## Reproduce the result

Use Python 3.12. All inputs are generated locally. No clinical scans, external datasets or GPU are required.

```bash
git clone --branch portfolio --single-branch https://github.com/skudarevalex/ct-image-quality-analyzer.git
cd ct-image-quality-analyzer
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiment/requirements.txt
python -m unittest discover -s experiment -v
python experiment/check_against_source.py
python experiment/validation.py
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. Run the commands from the repository root. The final command writes a trial-level CSV, JSON summary, PDF and PNG to `results/`.

## Validation design

1. **Generate a known signal.** Place two inserts in a 128 × 128 phantom. Add rounded Gaussian noise with a nominal standard deviation of 16 HU. Verify exact pixel recovery after writing and reading a minimal in-memory DICOM fixture. This checks pixel handling only.
2. **Control the comparison.** Each trial uses the same noisy input for the unfiltered baseline and both filters. Measure sample standard deviation in a fixed 20 × 20 background region. Divide the small insert’s mean intensity above background by its true 60 HU contrast to estimate percentage recovery.
3. **Check the original code.** The [cross-check](experiment/check_against_source.py) calls the repository’s [noise function](src/metrics/traditional.py) with outlier rejection disabled. All three first-trial measurements agree with a separate NumPy calculation. Six unit tests cover pixel scaling, known values, offset invariance, invalid arrays, reproducibility and paired resampling.
4. **Quantify uncertainty.** Resample 100 whole trials with replacement 5,000 times. Report the 2.5th and 97.5th percentiles of mean paired differences. These intervals describe random noise under one fixed simulation design.

The experiment uses synthetic arrays and Gaussian smoothing. It cannot establish clinical detectability, dose reduction or the performance of any commercial reconstruction algorithm. The larger insert is visual context only.

<details>
<summary>Additional quick check for noise, CNR and SNR</summary>

```bash
python scripts/check_roi_metrics.py
```

### Expected output

```text
Noise    CNR    SNR
  2.0   10.0   15.0
  4.0    5.0    7.5
```

The [check](scripts/check_roi_metrics.py) places two 3 × 3 regions side by side. Their means stay fixed at 10 and 30 while the sample standard deviation doubles in both regions. The contrast-to-noise ratio (CNR) and signal-to-noise ratio (SNR) therefore halve. An assertion fails if any value differs from its expected result beyond numerical tolerance.

| Quantity | Calculation in this example |
| --- | --- |
| Noise | Background sample standard deviation, with outlier filtering disabled |
| CNR | (Signal mean − background mean) / background sample standard deviation |
| SNR | Signal mean / signal sample standard deviation |

ROI coordinates follow `(x, y, width, height)`, with the origin at the top left. The check exercises [three metric functions](src/metrics/traditional.py) directly. It does not evaluate diagnostic performance or establish dose equivalence.


</details>

## Explore the code

| Question | Implementation |
| --- | --- |
| How are DICOM slices read and regions extracted? | [DICOM utilities](src/data/loaders.py) |
| How similar are two images? | [Structural metrics](src/metrics/structural.py) |
| How is noise distributed across spatial frequencies? | [Noise power spectrum](src/metrics/noise.py) |
| How does spatial resolution vary with frequency? | [Transfer functions](src/metrics/transfer.py) |
| How are image properties combined for a detection task? | [Model observer metrics](src/metrics/detectability.py) |

## Scope and limitations

The installation above covers the synthetic experiment and ROI checks. The original phantom and clinical scripts have unresolved imports, including a mismatch between the expected `DicomLoader` class and the functions in `src/data/loaders.py`. The two loader modules in `data/` and `src/data/` expose different interfaces. The full pipelines require additional dependencies and verification before use. Most original comments and messages are in Russian.

Keep clinical images, identifiers, private paths and exported results out of version control. The clinical analysis code can include input identifiers in filenames and CSV rows. Use synthetic data for demonstrations.


## Project background

The original project was developed for internal use in the Philips Clinical Science GIG. The synthetic demonstration was added separately for this portfolio. No redistribution rights are granted by this README.

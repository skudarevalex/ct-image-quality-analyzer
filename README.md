# CT image quality analyzer

Python tools for comparing CT reconstructions across exposure settings. The simplest question you can test here is how image noise changes the visibility of a fixed intensity difference. The example below runs the repository’s region-of-interest (ROI) functions on two small arrays. It requires no scanner, patient data or model weights.

**Project status** — Research prototype by Alexey Skudarev. The original project was developed for internal use in the Philips Clinical Science GIG. This notice does not grant permission to redistribute the code or use it clinically.

## Run the synthetic check

Use Python 3.12 from a terminal. These commands check out the documentation branch containing the example.

```bash
git clone --branch docs/english-quickstart https://github.com/skudarevalex/ct-image-quality-analyzer.git
cd ct-image-quality-analyzer
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0
python scripts/check_roi_metrics.py
```

On Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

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

## Explore the code

| Question | Implementation |
| --- | --- |
| How are DICOM slices read and regions extracted? | [DICOM utilities](src/data/loaders.py) |
| How similar are two images? | [Structural metrics](src/metrics/structural.py) |
| How is noise distributed across spatial frequencies? | [Noise power spectrum](src/metrics/noise.py) |
| How does spatial resolution vary with frequency? | [Transfer functions](src/metrics/transfer.py) |
| How are image properties combined for a detection task? | [Model observer metrics](src/metrics/detectability.py) |

## Scope and limitations

The minimal installation covers only the synthetic check. The original phantom and clinical scripts have unresolved imports, including a mismatch between the expected `DicomLoader` class and the functions in `src/data/loaders.py`. The two loader modules in `data/` and `src/data/` expose different interfaces. The full pipelines require additional dependencies and verification before use. Most original comments and messages are in Russian.

Keep clinical images, identifiers, private paths and exported results out of version control. The clinical analysis code can include input identifiers in filenames and CSV rows. Use synthetic data for demonstrations.

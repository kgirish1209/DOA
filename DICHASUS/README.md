# Direction-of-Arrival Estimation on Real Array Data (DICHASUS)

SDET project, IIIT Hyderabad: Nihaal Appana, Aneesh Vajrapu, Girish Kakalwar, Pranay Pappu.

We implement seven classical DoA methods (conventional/delay-and-sum beamformer, Capon/MVDR, linear
prediction, deterministic maximum likelihood, MUSIC, Root-MUSIC and Minimum Norm), test them in
simulation on a λ/2 uniform linear array, and run them on real measurements from the
[DICHASUS](https://dichasus.inue.uni-stuttgart.de) channel-sounder dataset.

**Main result.** On 12,847 calibrated indoor line-of-sight measurements (one transmitter, 8-element
λ/2 row), the conventional beamformer, ML, MUSIC and Root-MUSIC reach about **2° median error**;
Capon and Minimum Norm about 3°; linear prediction fails (21.7°). The error grows towards endfire,
as the theory predicts, and the MUSIC orthogonality principle holds approximately.

## Folder layout

```
src/            array model, estimators and DICHASUS reader (pure Python, no TensorFlow)
  steering.py      ULA steering vector a(θ), μ = −2π(Δ/λ)sinθ; configure(alpha, sign)
  estimators.py    DAS, Capon, LP, ML (dml), MUSIC, Root-MUSIC, Min-Norm (+ ESPRIT, SML)
  dichasus.py      TFRecord reader, published REFTX calibration, 32×32 covariance cache
  sim.py           synthetic snapshots x = A s + n
  metrics.py, preprocessing.py, plotstyle.py
experiments/    e10 … e14 (see below)
tools/          download_parallel.py: resumable parallel downloader for DaRUS files
data/dichasus/015x/   spec.json (array geometry, channel map) and the calibration offsets
results/        tables (.md) and per-record estimates (e10_dichasus_estimates.csv.gz)
figures/        E10/E11 figures
report/         IEEE-format project report (report.tex, report.pdf, figures/)
slides/         11-slide Beamer presentation (doa_slides.tex, DoA_Presentation.pdf, figs/)
```

## Experiments

| Script | What it does |
|---|---|
| `e10_dichasus_los.py` | Builds the covariance per record, checks the array orientation / sign, runs all methods (M = 8 and 4), near-field check, run time, eigenvalue and orthogonality diagnostics |
| `e11_angle_vs_time.py` | Sorts records by timestamp; true vs estimated angle over the 13.8-min recording |
| `e12_report_figures.py` | Report figures for the seven methods (CDF, error vs angle, scatter, spectra) |
| `e13_report_extra.py` | Synthetic resolution / RMSE-vs-CRB sweeps, array layout, room map, eigenvalues |
| `e14_slide_figures.py` | Re-simulated slide figures at slide size (DAS vs Capon, MUSIC vs ML, MUSIC vs Min-Norm, Root-MUSIC roots, resolution vs SNR) and real-data figures |

`python run_all.py` runs all of them; `python run_all.py e14_slide_figures` runs one.

## Getting the data

The measurement file is 3.5 GB and is **not** in this repository. Download run 0152 of
`dichasus-015x` from DaRUS (University of Stuttgart) into `data/dichasus/015x/`:

```
python tools/download_parallel.py 68404 data/dichasus/015x/dichasus-0152.tfrecords
```

(DaRUS limits each connection to ~0.15 MB/s; the tool uses 16 range requests and can resume.)
The first run of E10 builds `dichasus-0152_cov128.npz` (~110 MB, also git-ignored). E12–E14's
real-data figures read `results/e10_dichasus_estimates.csv.gz`, which is included.

## Method in brief

1. **CSI → covariance.** Each record is one OFDM channel measurement (32 antennas × 1024 subcarriers)
   at one time instant. We apply the published per-antenna phase/timing calibration, keep the 128
   centre subcarriers (6.25 MHz, λ varies only ±0.25 %), take one row of 8 antennas (a λ/2 ULA) and
   form R = h hᴴ/128, averaged over the 4 identical rows → 8×8, 512 snapshots. Subcarriers act as
   snapshots: hᵢ = a(θ)Gᵢ + wᵢ.
2. **Ground truth** is the 3-D angle between the array row and the transmitter (the array is 1.2 m
   above it), from the tachymeter position. Using the flat floor-plan angle instead adds ≈1.2° error.
3. **Valid records:** 12,847 of 13,496. All have a position; the 649 dropped ones have the
   transmitter beside the array (x ≥ −0.5 m, near ±90°).
4. **ML** is deterministic ML, i.e. least squares: maximise tr{P_A(θ) R}; the noise power drops out.

## Results (M = 8, median absolute error)

| Method | Median | Within 5° | Time / estimate |
|---|---|---|---|
| Root-MUSIC | 1.96° | 82.0 % | 0.5 ms |
| Conventional | 1.97° | 82.6 % | 3.8 ms |
| ML | 1.97° | 82.6 % | 4.4 ms |
| MUSIC | 1.99° | 81.5 % | 2.8 ms |
| Capon | 2.77° | 69.7 % | 3.6 ms |
| Minimum Norm | 3.19° | 70.6 % | 2.2 ms |
| LP | 21.68° | 26.4 % | 0.3 ms |

Full tables: `results/e10_dichasus_los.md` and the report.

## Reference

F. Euchner, M. Gauger, S. Dörner and S. ten Brink, "A distributed massive MIMO channel sounder for
'big CSI data'-driven machine learning," WSA 2021. Dataset dichasus-015x, DaRUS, University of Stuttgart.

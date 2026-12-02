# E10 DICHASUS 015x (indoor LOS lab room), run dichasus-0152

datapoints: 13496, wavelength 0.2357 m, spacing 0.118 m = 0.501 λ

valid datapoints (tachymeter OK, in front of array): 12847

## Orientation / sign check (DAS, M = 8, all valid points)

| column direction | SIGN | median abs err | corr |
|---|---|---|---|
| +y | +1 | 1.95 | 0.955 |
| +y | -1 | 41.22 | -0.955 |
| -y | +1 | 41.22 | -0.955 |
| -y | -1 | 1.95 | 0.955 |

(+y, SIGN +1) and (−y, SIGN −1) are the same model: flipping the column direction and the sign of μ cancel.

Chosen: columns run along -y, SIGN = -1.  True cone angles span -65° to 42°; distance 1.3–6.6 m (median 4.5 m).

## Accuracy, d = 1 (median |err| [IQR], mean |err|, RMSE, P90) in degrees

| method | M = 8: median [IQR] | mean | RMSE | P90 | M = 4: median [IQR] | mean | RMSE | P90 |
|---|---|---|---|---|---|---|---|---|
| DAS | 1.97 [0.94–3.82] | 4.05 | 8.16 | 8.11 | 2.88 [1.30–6.10] | 5.37 | 9.54 | 11.57 |
| Capon | 2.77 [1.26–6.17] | 5.96 | 10.75 | 15.85 | 3.31 [1.53–6.56] | 5.65 | 9.44 | 12.53 |
| MUSIC | 1.99 [0.95–3.94] | 4.21 | 8.44 | 8.63 | 2.92 [1.31–6.24] | 5.48 | 9.66 | 12.05 |
| MinNorm | 3.19 [1.56–5.66] | 5.41 | 9.52 | 11.37 | 3.14 [1.39–6.45] | 5.88 | 10.83 | 12.61 |
| Root-MUSIC | 1.96 [0.94–3.86] | 4.13 | 8.30 | 8.52 | 2.92 [1.31–6.25] | 5.52 | 9.81 | 12.10 |
| LP (Pisarenko) | 21.68 [4.52–44.99] | 28.29 | 38.74 | 67.58 | 6.97 [2.71–23.27] | 16.72 | 26.99 | 49.60 |
| Root-MinNorm | 3.15 [1.55–5.63] | 5.39 | 9.42 | 11.85 | 3.12 [1.39–6.42] | 5.76 | 10.41 | 12.43 |
| ESPRIT | 2.64 [1.16–5.73] | 4.73 | 8.02 | 10.56 | 2.90 [1.29–6.30] | 5.30 | 9.00 | 12.18 |
| DML | 1.97 [0.94–3.82] | 4.05 | 8.16 | 8.11 | 2.88 [1.30–6.10] | 5.37 | 9.54 | 11.57 |
| Kay phase-diff (DICHASUS tutorial) | 2.10 [0.97–4.90] | 6.02 | 11.64 | 20.04 | – | – | – | – |

## Ground-truth definition: error against the 3-D cone angle vs the flat-map azimuth

| method (M = 8) | median / mean abs err vs cone angle | median / mean abs err vs flat azimuth |
|---|---|---|
| MUSIC | 1.99 / 4.21 | 3.17 / 6.20 |
| DAS | 1.97 / 4.05 | 3.17 / 6.05 |
| Kay phase-diff (DICHASUS tutorial) | 2.10 / 6.02 | 3.24 / 8.02 |

## Near-field check: median |err| (MUSIC) by distance; far-field limit 2D²/λ = 5.8 m (M=8), 1.1 m (M=4)

| distance (m) | n | M = 8 | M = 4 |
|---|---|---|---|
| 0.0–1.5 | 175 | 1.11 | 0.90 |
| 1.5–2.5 | 1150 | 1.68 | 2.45 |
| 2.5–3.5 | 2051 | 1.97 | 3.42 |
| 3.5–5.0 | 4763 | 2.14 | 3.41 |
| 5.0–7.0 | 4708 | 2.02 | 2.69 |

## Runtime per datapoint (µs, single call, first 300 datapoints)

| method | M = 8 | M = 4 |
|---|---|---|
| DAS | 3760 | 1414 |
| Capon | 3634 | 1302 |
| MUSIC | 2804 | 1258 |
| MinNorm | 2208 | 1405 |
| Root-MUSIC | 537 | 328 |
| LP (Pisarenko) | 270 | 221 |
| Root-MinNorm | 345 | 97 |
| ESPRIT | 220 | 216 |
| DML | 4419 | 1789 |

## Diagnostics (compare with DeepAoANet E01/E04)

| quantity | DICHASUS 015x (M = 8) | DeepAoANet (E04) |
|---|---|---|
| λ2/λ1 median (dB) | -6.8 | −23 to −28 |
| A1 orthogonality aᴴE_NE_Nᴴa/M at θ_true, median | 0.235 | 0.61–0.93 |
| same at a random angle (control) | 0.980 | 0.72 |
| adjacent-element phase residual vs ideal, median | 17.7° | 57–100° RMS |
| median per-antenna SNR (dB) | 19.1 | 20–26 |

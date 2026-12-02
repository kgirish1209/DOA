# E11 Angle vs time, DICHASUS 015x run dichasus-0152 (M=8 (full row))

All CSIs in the run: 13496; valid (tachymeter OK, in front of array): 12847.

Valid CSIs span 828 s (13.8 min). Time between consecutive valid CSIs (sorted): median 48 ms, 95th percentile 144 ms; 1 gaps longer than 1 s (transmitter behind the array or no tachymeter fix).
File order is not time order: 27 % of consecutive records step backwards in time, so we sort by `time`.

True angle changes by a median 0.07° (95th pct 0.25°) between consecutive CSIs, i.e. the robot moves slowly compared with the sampling rate.

## Error per minute of the recording (median |error|, °)

| minute | CSIs | true angle range | MUSIC | DAS | LP (Pisarenko) | Root-MUSIC |
|---|---|---|---|---|---|---|
| 0 | 872 | -20° … -2° | 1.15 | 1.15 | 20.94 | 1.13 |
| 1 | 848 | -38° … -8° | 1.93 | 1.94 | 22.92 | 1.92 |
| 2 | 911 | -50° … -12° | 2.25 | 2.27 | 23.63 | 2.24 |
| 3 | 918 | -56° … -18° | 3.13 | 3.02 | 24.70 | 3.03 |
| 4 | 855 | -58° … -2° | 1.58 | 1.55 | 21.40 | 1.55 |
| 5 | 974 | -65° … -22° | 4.64 | 4.36 | 24.75 | 4.47 |
| 6 | 943 | -64° … -27° | 4.01 | 3.92 | 25.52 | 3.86 |
| 7 | 940 | -64° … 42° | 2.64 | 2.35 | 23.96 | 2.54 |
| 8 | 956 | -9° … 32° | 1.66 | 1.66 | 21.17 | 1.65 |
| 9 | 983 | 23° … 41° | 3.91 | 3.88 | 21.21 | 3.89 |
| 10 | 963 | 15° … 33° | 2.47 | 2.37 | 21.92 | 2.40 |
| 11 | 950 | 6° … 21° | 1.71 | 1.67 | 19.63 | 1.73 |
| 12 | 951 | -2° … 11° | 1.13 | 1.13 | 19.81 | 1.12 |
| 13 | 783 | -7° … -1° | 0.77 | 0.78 | 14.69 | 0.77 |

## Tracking quality

| method | median abs err, per CSI (°) | median abs err, 1-s median of estimates (°) | corr(θ̂(t), θ(t)) |
|---|---|---|---|
| MUSIC | 1.99 | 1.80 | 0.953 |
| DAS | 1.97 | 1.81 | 0.956 |
| LP (Pisarenko) | 21.68 | 8.52 | 0.205 |
| Root-MUSIC | 1.96 | 1.78 | 0.954 |
| Capon | 2.77 | 2.25 | 0.916 |
| MinNorm | 3.19 | 3.01 | 0.942 |
| ESPRIT | 2.64 | 2.47 | 0.967 |
| DML | 1.97 | 1.81 | 0.956 |

The 1-s column smooths ~20 consecutive estimates (the angle moves < 2° in that time). It barely helps: the remaining error is a slowly varying BIAS that depends on where the robot is (multipath / residual calibration), not random noise from one CSI to the next.

Zoom window: 415–475 s (true angle sweeps 106°).

Figures: `figures/e11_angle_vs_time.png`, `figures/e11_angle_vs_time_zoom.png`.

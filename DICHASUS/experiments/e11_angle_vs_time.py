"""E11 - DICHASUS run 0152: true and estimated angle as a function of TIME.

Every CSI has a timestamp (`time`) and a tachymeter position.  E10 estimated one angle per CSI
(each CSI on its own, 128 subcarriers x 4 rows).  Here we re-attach the timestamps, sort by time
(the file order is partly shuffled) and plot the trajectory theta(t) with the estimates on top.
Reads E10's outputs; run E10 first.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

import dichasus as dc
import plotstyle as ps

plt = ps.plt
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DSET = os.path.join(dc.DDIR, "015x")
RUN = "dichasus-0152"
CFG = "M=8 (full row)"
SHOW = ["MUSIC", "DAS", "LP (Pisarenko)"]

# same valid-point mask as E10, so rows line up with E10's estimate table
D = dc.load_cache(DSET, RUN)
P = D["tachy"]
ok = np.all(np.isfinite(P), 1) & (np.abs(P).sum(1) > 0) & (P[:, 0] < -0.5)
t_all = D["time"]
t = t_all[ok]
df = pd.read_csv(os.path.join(OUT, "e10_dichasus_estimates.csv.gz"))
df = df[df.cfg == CFG]

est = {}
for m in SHOW + ["Root-MUSIC", "Capon", "MinNorm", "ESPRIT", "DML"]:
    g = df[df.method == m]
    assert len(g) == ok.sum(), (m, len(g), ok.sum())
    est[m] = g.est.to_numpy()
theta = df[df.method == "MUSIC"].theta.to_numpy()
dist = df[df.method == "MUSIC"].dist.to_numpy()

o = np.argsort(t)
t0 = t[o][0]
ts = (t[o] - t0)
th = theta[o]
E = {m: v[o] for m, v in est.items()}
dt = np.diff(ts)


def broken(x, y, gap=1.0):
    """Insert NaN where consecutive samples are > gap s apart so lines don't bridge gaps."""
    br = np.where(np.diff(x) > gap)[0] + 1
    return np.insert(x, br, np.nan), np.insert(y, br, np.nan)


# ---------------------------------------------------------------- statistics
lines = ["# E11 Angle vs time, DICHASUS 015x run %s (%s)\n" % (RUN, CFG)]
lines.append("All CSIs in the run: %d; valid (tachymeter OK, in front of array): %d.\n" % (len(t_all), ok.sum()))
lines.append("Valid CSIs span %.0f s (%.1f min). Time between consecutive valid CSIs (sorted): median %.0f ms, "
             "95th percentile %.0f ms; %d gaps longer than 1 s (transmitter behind the array or no tachymeter fix)."
             % (ts[-1], ts[-1] / 60, 1e3 * np.median(dt), 1e3 * np.percentile(dt, 95), np.sum(dt > 1)))
lines.append("File order is not time order: %.0f %% of consecutive records step backwards in time, so we sort by `time`.\n"
             % (100 * np.mean(np.diff(t_all) < 0)))
dth = np.abs(np.diff(th))
lines.append("True angle changes by a median %.2f° (95th pct %.2f°) between consecutive CSIs, "
             "i.e. the robot moves slowly compared with the sampling rate.\n" % (np.median(dth), np.percentile(dth, 95)))

lines.append("## Error per minute of the recording (median |error|, °)\n")
hdr = "| minute | CSIs | true angle range | " + " | ".join(SHOW + ["Root-MUSIC"]) + " |"
lines.append(hdr)
lines.append("|" + "---|" * (3 + len(SHOW) + 1))
mins = (ts // 60).astype(int)
for k in np.unique(mins):
    s = mins == k
    cells = ["%.2f" % np.nanmedian(np.abs(E[m][s] - th[s])) for m in SHOW + ["Root-MUSIC"]]
    lines.append("| %d | %d | %.0f° … %.0f° | %s |" % (k, s.sum(), th[s].min(), th[s].max(), " | ".join(cells)))

# tracking: does the estimate follow the true angle in time?
lines.append("\n## Tracking quality\n")
lines.append("| method | median abs err, per CSI (°) | median abs err, 1-s median of estimates (°) | corr(θ̂(t), θ(t)) |")
lines.append("|---|---|---|---|")
bins = np.floor(ts).astype(int)
ub = np.unique(bins)
thb = np.array([np.mean(th[bins == b]) for b in ub])
for m in SHOW + ["Root-MUSIC", "Capon", "MinNorm", "ESPRIT", "DML"]:
    eb = np.array([np.nanmedian(E[m][bins == b]) for b in ub])
    good = np.isfinite(E[m])
    c = np.corrcoef(E[m][good], th[good])[0, 1]
    lines.append("| %s | %.2f | %.2f | %.3f |" % (m, np.nanmedian(np.abs(E[m] - th)), np.nanmedian(np.abs(eb - thb)), c))
lines.append("\nThe 1-s column smooths ~20 consecutive estimates (the angle moves < 2° in that time). It barely "
             "helps: the remaining error is a slowly varying BIAS that depends on where the robot is "
             "(multipath / residual calibration), not random noise from one CSI to the next.")

# ---------------------------------------------------------------- figure 1: full recording
fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.4, 1.2]})
a = ax[0]
for m in ["LP (Pisarenko)", "DAS", "MUSIC"]:
    a.plot(ts / 60, E[m], ".", ms=1.6, alpha=0.45 if m != "MUSIC" else 0.7, color=ps.METHOD_COLOR[m], label="%s estimate" % m)
x, y = broken(ts, th)
a.plot(x / 60, y, color=ps.INK, lw=1.4, label="true angle (tachymeter)")
a.set_ylabel("angle θ (°)")
a.set_ylim(-90, 90)
a.set_title("DICHASUS run 0152: true angle and per-CSI estimates over time (M = 8, one estimate per CSI)")
a.legend(loc="lower left", ncol=4, markerscale=6, fontsize=9)

a = ax[1]
win = 41
for m in ["DAS", "MUSIC", "LP (Pisarenko)"]:
    err = np.abs(E[m] - th)
    rm = pd.Series(err).rolling(win, center=True, min_periods=10).median().to_numpy()
    x, y = broken(ts, rm)
    a.plot(x / 60, y, color=ps.METHOD_COLOR[m], lw=1.3, label=m)
a.set_yscale("log")
a.set_ylabel("|error| (°)\nrolling median of %d" % win)
a.legend(loc="upper left", ncol=3, fontsize=9)

a = ax[2]
x, y = broken(ts, dist[o])
a.plot(x / 60, y, color=ps.INK2, lw=1.2)
a.set_ylabel("distance (m)")
a.set_xlabel("time since first valid CSI (minutes)")
ps.save(fig, "e11_angle_vs_time.png")

# ---------------------------------------------------------------- figure 2: 60-s zoom
# pick the 60-s window with the widest sweep of true angle (most informative)
best, bw = 0, None
for s0 in np.arange(0, ts[-1] - 60, 5):
    s = (ts >= s0) & (ts < s0 + 60)
    if s.sum() > 300 and np.ptp(th[s]) > best:
        best, bw = np.ptp(th[s]), s0
s = (ts >= bw) & (ts < bw + 60)
fig, a = plt.subplots(figsize=(11, 4.2))
x, y = broken(ts[s], th[s])
a.plot(x - bw, y, color=ps.INK, lw=1.6, label="true angle")
for m in ["DAS", "MUSIC", "Root-MUSIC"]:
    a.plot(ts[s] - bw, E[m][s], ".", ms=3, alpha=0.8, color=ps.METHOD_COLOR[m], label=m)
a.set_xlabel("time (s), window starting %.0f s into the recording" % bw)
a.set_ylabel("angle θ (°)")
a.set_title("60-s zoom: every dot is one CSI (≈ 48 ms apart); estimates follow the true trajectory")
a.legend(loc="best", ncol=4, markerscale=2, fontsize=9)
ps.save(fig, "e11_angle_vs_time_zoom.png")
lines.append("\nZoom window: %.0f–%.0f s (true angle sweeps %.0f°).\n" % (bw, bw + 60, best))
lines.append("Figures: `figures/e11_angle_vs_time.png`, `figures/e11_angle_vs_time_zoom.png`.")

open(os.path.join(OUT, "e11_angle_vs_time.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

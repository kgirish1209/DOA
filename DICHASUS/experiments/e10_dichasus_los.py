"""E10 - DICHASUS dichasus-015x (Indoor LOS lab room, run 0152): the 'theory holds' half.

Array: 4 x 8 grid, 0.118 m = lambda/2 at 1.272 GHz, centre (0, 0, 1.2) m, facing -x (spec.json).
ULA used by the slide algorithms = one horizontal ROW of 8 antennas (physical order from the
`assignments` table).  Covariance per datapoint = average over the 4 identical rows (vertical
smoothing) of R_row, each R_row from 128 centre subcarriers (frequency snapshots), after the
published REFTX phase/time-offset calibration.

Ground truth: the angle to the ROW AXIS (cone angle), using the 3-D tachymeter position:
    sin(theta) = u_row . (p_tx - p_array) / |p_tx - p_array|
(the array is 1.2 m above the transmitter, so the flat-map azimuth would be biased).
Configurations: M = 8 (full row) and M = 4 (central 4 columns, like DeepAoANet).
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

import dichasus as dc
import estimators as est
import metrics as mt
import plotstyle as ps
import preprocessing as pp
import steering as st

plt = ps.plt
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DSET = os.path.join(dc.DDIR, "015x")
RUN = sys.argv[1] if len(sys.argv) > 1 else "dichasus-0152"
st.configure(alpha=0.5)
lines = ["# E10 DICHASUS 015x (indoor LOS lab room), run %s\n" % RUN]

# ---------------------------------------------------------------- load / cache
cache = os.path.join(DSET, "%s_cov128.npz" % RUN)
if not os.path.exists(cache):
    t = time.time()
    dc.build_cache(DSET, RUN)
    print("cache built in %.0f s" % (time.time() - t))
D = dc.load_cache(DSET, RUN)
spec = dc.load_spec(DSET)
grid = dc.antenna_grid(spec)                  # (4 rows, 8 cols) -> channel index
R32, P = D["R"], D["tachy"]
lam = dc.wavelength(spec)
arr = np.asarray(spec["antennas"][0]["location"], float)
dx = spec["antennas"][0]["spacingX"]
lines.append("datapoints: %d, wavelength %.4f m, spacing %.3f m = %.3f λ\n" % (len(R32), lam, dx, dx / lam))

# valid ground truth: finite tachymeter position, transmitter in FRONT of the array (x < -0.5 m)
ok = np.all(np.isfinite(P), 1) & (np.abs(P).sum(1) > 0) & (P[:, 0] < -0.5)
lines.append("valid datapoints (tachymeter OK, in front of array): %d\n" % ok.sum())
R32, P, snr = R32[ok], P[:, :3][ok], D["snr"][ok]


def row_cov(R, cols):
    """Average over the 4 rows of the sub-covariance for the given columns (physical order)."""
    acc = 0
    for r in range(grid.shape[0]):
        ch = grid[r, cols]
        acc = acc + R[:, ch][:, :, ch] if R.ndim == 3 else acc + R[np.ix_(ch, ch)]
    return acc / grid.shape[0]


def true_angle(P, u_row):
    v = P - arr[None, :]
    return np.rad2deg(np.arcsin(v @ u_row / np.linalg.norm(v, axis=1)))


dist = np.linalg.norm(P - arr[None, :], axis=1)

# ---------------------------------------------------------------- rule 3: which way do columns run?
cfgs = {"M=8 (full row)": np.arange(8), "M=4 (central columns)": np.arange(2, 6)}
Rm = {k: row_cov(R32, c) for k, c in cfgs.items()}
best = None
lines.append("## Orientation / sign check (DAS, M = 8, all valid points)\n")
lines.append("| column direction | SIGN | median abs err | corr |\n|---|---|---|---|")
for udir, u in (("+y", np.array([0, 1.0, 0])), ("-y", np.array([0, -1.0, 0]))):
    th = true_angle(P, u)
    for s in (+1, -1):
        st.configure(sign=s)
        e = np.array([est.peaks(est.das(R), 1)[0] for R in Rm["M=8 (full row)"][::5]]) - th[::5]
        c = np.corrcoef(e + th[::5], th[::5])[0, 1]
        lines.append("| %s | %+d | %.2f | %.3f |" % (udir, s, np.median(np.abs(e)), c))
        if best is None or np.median(np.abs(e)) < best[0]:
            best = (np.median(np.abs(e)), udir, u, s)
_, udir, U_ROW, SIGN = best
st.configure(sign=SIGN)
theta = true_angle(P, U_ROW)
v = P - arr[None, :]
az = np.rad2deg(np.arctan2(v @ U_ROW, -v[:, 0]))  # flat-map azimuth (ignores the 1.2 m height difference)
lines.append("\n(+y, SIGN +1) and (−y, SIGN −1) are the same model: flipping the column direction and the sign of μ cancel.")
lines.append("\nChosen: columns run along %s, SIGN = %+d.  True cone angles span %.0f° to %.0f°; "
             "distance %.1f–%.1f m (median %.1f m).\n" % (udir, SIGN, theta.min(), theta.max(),
                                                          dist.min(), dist.max(), np.median(dist)))

# ---------------------------------------------------------------- all methods, d = 1
methods = est.all_methods()
rows = []
rt = {}
for cname, RR in Rm.items():
    for m, f in methods.items():
        e_ = []
        for R in RR:
            r = f(R, 1)
            e_.append(r[0] if len(r) else np.nan)
        e_ = np.array(e_)
        t0 = time.perf_counter()
        for R in RR[:300]:
            f(R, 1)
        rt[(cname, m)] = (time.perf_counter() - t0) / 300 * 1e6
        rows.append(pd.DataFrame({"cfg": cname, "method": m, "theta": theta, "az": az, "dist": dist, "est": e_,
                                  "err": e_ - theta}))
# DICHASUS tutorial baseline: Kay phase-difference estimator on adjacent horizontal neighbours
def kay(x):
    N = len(x)
    w = (3 / 2 * N) / (N ** 2 - 1) * (1 - ((np.arange(N - 1) - (N / 2 - 1)) / (N / 2)) ** 2)
    return np.sum(w * np.angle(np.conj(x[:-1]) * x[1:]))
u1 = np.array([np.linalg.eigh(R)[1][:, -1] for R in Rm["M=8 (full row)"]])
dphi = np.array([kay(u) for u in u1])
kay_est = np.rad2deg(np.arcsin(np.clip(-SIGN * dphi / np.pi, -1, 1)))
rows.append(pd.DataFrame({"cfg": "M=8 (full row)", "method": "Kay phase-diff (DICHASUS tutorial)", "theta": theta,
                          "az": az, "dist": dist, "est": kay_est, "err": kay_est - theta}))
df = pd.concat(rows, ignore_index=True)
df.to_csv(os.path.join(OUT, "e10_dichasus_estimates.csv.gz"), index=False, compression="gzip")

lines.append("## Accuracy, d = 1 (median |err| [IQR], mean |err|, RMSE, P90) in degrees\n")
lines.append("| method | M = 8: median [IQR] | mean | RMSE | P90 | M = 4: median [IQR] | mean | RMSE | P90 |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for m in list(methods) + ["Kay phase-diff (DICHASUS tutorial)"]:
    cells = []
    for cname in cfgs:
        g = df[(df.cfg == cname) & (df.method == m)]
        if len(g) == 0:
            cells += ["–"] * 4
            continue
        s = mt.summary(g.err.to_numpy())
        cells += ["%.2f [%.2f–%.2f]" % (s["median_abs"], s["p25"], s["p75"]), "%.2f" % s["mean_abs"],
                  "%.2f" % s["rmse"], "%.2f" % s["p90"]]
    lines.append("| %s | %s |" % (m, " | ".join(cells)))

# ground-truth definition: 3-D cone angle (ours) vs flat-map azimuth (DICHASUS tutorial)
lines.append("\n## Ground-truth definition: error against the 3-D cone angle vs the flat-map azimuth\n")
lines.append("| method (M = 8) | median / mean abs err vs cone angle | median / mean abs err vs flat azimuth |\n|---|---|---|")
for m in ("MUSIC", "DAS", "Kay phase-diff (DICHASUS tutorial)"):
    g = df[(df.cfg == "M=8 (full row)") & (df.method == m)]
    e1, e2 = np.abs(g.est - g.theta), np.abs(g.est - g.az)
    lines.append("| %s | %.2f / %.2f | %.2f / %.2f |" % (m, np.nanmedian(e1), np.nanmean(e1), np.nanmedian(e2), np.nanmean(e2)))

# error vs distance (near-field check) and vs angle
lines.append("\n## Near-field check: median |err| (MUSIC) by distance; far-field limit 2D²/λ = %.1f m (M=8), %.1f m (M=4)\n"
             % (2 * (7 * dx) ** 2 / lam, 2 * (3 * dx) ** 2 / lam))
bins = [0, 1.5, 2.5, 3.5, 5, 7, 20]
lines.append("| distance (m) | n | M = 8 | M = 4 |\n|---|---|---|---|")
for lo, hi in zip(bins[:-1], bins[1:]):
    msk = (dist >= lo) & (dist < hi)
    if msk.sum() == 0:
        continue
    c = []
    for cname in cfgs:
        g = df[(df.cfg == cname) & (df.method == "MUSIC")]
        c.append("%.2f" % np.nanmedian(np.abs(g.err.to_numpy()[msk])))
    lines.append("| %.1f–%.1f | %d | %s |" % (lo, hi, msk.sum(), " | ".join(c)))

lines.append("\n## Runtime per datapoint (µs, single call, first 300 datapoints)\n\n| method | M = 8 | M = 4 |\n|---|---|---|")
for m in methods:
    lines.append("| %s | %.0f | %.0f |" % (m, rt[("M=8 (full row)", m)], rt[("M=4 (central columns)", m)]))

# ---------------------------------------------------------------- diagnostics vs DeepAoANet
R8 = Rm["M=8 (full row)"]
Rn = pp.gain_normalise(R8)
w = np.linalg.eigvalsh(Rn)[:, ::-1]
wn = 10 * np.log10(w / w.sum(1, keepdims=True))
a_true = st.steer(theta, 8).T
En = np.array([est.noise_subspace(R, 1) for R in R8])
orth = np.sum(np.abs(np.einsum("km,kmn->kn", a_true.conj(), En)) ** 2, 1) / 8
rng = np.random.default_rng(0)
a_rand = st.steer(rng.uniform(-90, 90, len(R8)), 8).T
orth_r = np.sum(np.abs(np.einsum("km,kmn->kn", a_rand.conj(), En)) ** 2, 1) / 8
C = pp.gain_normalise(R8)
adj = np.abs(np.rad2deg(np.angle(C[:, np.arange(7), np.arange(1, 8)] * np.conj(np.exp(1j * (-st.mu_of(theta)))[:, None]))))
lines.append("\n## Diagnostics (compare with DeepAoANet E01/E04)\n")
lines.append("| quantity | DICHASUS 015x (M = 8) | DeepAoANet (E04) |\n|---|---|---|")
lines.append("| λ2/λ1 median (dB) | %.1f | −23 to −28 |" % np.median(wn[:, 1] - wn[:, 0]))
lines.append("| A1 orthogonality aᴴE_NE_Nᴴa/M at θ_true, median | %.3f | 0.61–0.93 |" % np.median(orth))
lines.append("| same at a random angle (control) | %.3f | 0.72 |" % np.median(orth_r))
lines.append("| adjacent-element phase residual vs ideal, median | %.1f° | 57–100° RMS |" % np.median(adj))
lines.append("| median per-antenna SNR (dB) | %.1f | 20–26 |" % np.nanmedian(snr))

# ---------------------------------------------------------------- figures
show = ["DAS", "Capon", "MUSIC", "MinNorm", "Root-MUSIC", "ESPRIT"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, cname in zip(axs, cfgs):
    for m in show:
        g = df[(df.cfg == cname) & (df.method == m)]
        b = np.round(g.theta / 5) * 5
        med = g.groupby(b).err.apply(lambda x: np.nanmedian(np.abs(x)))
        ax.plot(med.index, med.values, "-o", ms=3, lw=1.5, color=ps.METHOD_COLOR[m], label=m)
    ax.set_title(cname, fontsize=9)
    ax.set_xlabel("true angle to row axis (deg, 5° bins)")
    ax.set_yscale("log")
axs[0].set_ylabel("median |error| (deg)")
axs[0].legend(fontsize=7)
fig.suptitle("DICHASUS indoor LOS: error vs angle after calibration", fontsize=10)
ps.save(fig, "e10_error_vs_angle.png")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
g = df[(df.cfg == "M=8 (full row)") & (df.method == "MUSIC")]
ax = axs[0]
ax.scatter(g.theta, g.est, s=2, alpha=0.3, color=ps.METHOD_COLOR["MUSIC"], lw=0)
ax.plot([-90, 90], [-90, 90], "--", color=ps.GRAY, lw=1.2, label="ideal")
ax.set_xlabel("true angle (deg)")
ax.set_ylabel("MUSIC estimate (deg)")
ax.set_title("Estimate vs truth (M = 8, MUSIC)", fontsize=9)
ax.legend(fontsize=7)
ax = axs[1]
sc = ax.scatter(P[:, 0], P[:, 1], c=np.clip(np.abs(g.err), 0, 10), s=3, cmap="Blues", vmin=0, vmax=10)
ax.plot([arr[0]], [arr[1]], "s", color=ps.INK, ms=8)
ax.annotate("array (faces −x)", (arr[0], arr[1]), xytext=(-60, 10), textcoords="offset points", fontsize=8)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("|error| by transmitter position (clipped at 10°)", fontsize=9)
fig.colorbar(sc, ax=ax, label="|error| (deg)")
ps.save(fig, "e10_est_vs_true_map.png")

fig, ax = plt.subplots(figsize=(7, 3.4))
for k, lab in ((None, "θ_true"), (1, "random angle")):
    x = orth if k is None else orth_r
    ax.hist(np.log10(np.clip(x, 1e-8, 1)), bins=60, alpha=0.6, color=ps.SLOTS[2] if k is None else ps.GRAY, label=lab)
ax.set_xlabel("log10 aᴴ E_N E_Nᴴ a / M")
ax.set_ylabel("datapoints")
ax.set_title("A1 on DICHASUS: true steering vector is (nearly) orthogonal to the noise subspace")
ax.legend(fontsize=8)
ps.save(fig, "e10_orthogonality.png")

txt = "\n".join(lines)
print(txt)
open(os.path.join(OUT, "e10_dichasus_los.md"), "w", encoding="utf-8").write(txt + "\n")

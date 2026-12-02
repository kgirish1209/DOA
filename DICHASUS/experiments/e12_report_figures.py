"""E12 - figures for the IEEE project report (DICHASUS part), restricted to the methods the report
covers: conventional (DAS), Capon, LP, ML (DML), MUSIC, Root-MUSIC, Minimum Norm.  No ESPRIT.

Reads E10's estimate table and the DICHASUS covariance cache; writes into ../DoA_Report/figures/.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

import dichasus as dc
import estimators as est
import plotstyle as ps
import steering as st

plt = ps.plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "report", "figures")
os.makedirs(FIG, exist_ok=True)
DSET = os.path.join(dc.DDIR, "015x")
RUN = "dichasus-0152"
METHODS = ["DAS", "Capon", "LP (Pisarenko)", "DML", "MUSIC", "Root-MUSIC", "MinNorm"]
LABEL = {"DAS": "Conventional", "Capon": "Capon", "LP (Pisarenko)": "LP", "DML": "ML",
         "MUSIC": "MUSIC", "Root-MUSIC": "Root-MUSIC", "MinNorm": "Min-Norm"}

st.configure(alpha=0.5, sign=-1)          # E10 orientation check: columns along -y, SIGN = -1
U_ROW = np.array([0.0, -1.0, 0.0])

df = pd.read_csv(os.path.join(OUT, "e10_dichasus_estimates.csv.gz"))
lines = ["# E12 report figures (DICHASUS 015x run 0152), methods: " + ", ".join(LABEL[m] for m in METHODS) + "\n"]
lines.append("| method | M | median | IQR | mean | RMSE | P90 | % within 5° |")
lines.append("|---|---|---|---|---|---|---|---|")
for cfg, M in (("M=8 (full row)", 8), ("M=4 (central columns)", 4)):
    for m in METHODS:
        e = np.abs(df[(df.cfg == cfg) & (df.method == m)].err.to_numpy())
        e = e[np.isfinite(e)]
        lines.append("| %s | %d | %.2f | %.2f–%.2f | %.2f | %.2f | %.2f | %.1f |" % (
            LABEL[m], M, np.median(e), *np.percentile(e, [25, 75]), e.mean(), np.sqrt(np.mean(e ** 2)),
            np.percentile(e, 90), 100 * np.mean(e < 5)))

# ---------------------------------------------------------------- Fig A: CDF of |error| (M = 8 and 4)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, cfg, ttl in ((ax[0], "M=8 (full row)", "M = 8"), (ax[1], "M=4 (central columns)", "M = 4")):
    for m in METHODS:
        e = np.sort(np.abs(df[(df.cfg == cfg) & (df.method == m)].err.dropna().to_numpy()))
        ls = "--" if m == "DML" else "-"
        a.plot(e, np.arange(1, len(e) + 1) / len(e), ls, color=ps.METHOD_COLOR[m], lw=1.6, label=LABEL[m])
    a.set_xscale("log")
    a.set_xlim(0.05, 90)
    a.set_xlabel("absolute error (degrees)")
    a.set_title(ttl)
ax[0].set_ylabel("fraction of datapoints")
ax[1].legend(loc="lower right", fontsize=8)
ps.save(fig, os.path.join(FIG, "dich_cdf.png"))

# ---------------------------------------------------------------- Fig B: median |error| vs true angle (M = 8)
fig, a = plt.subplots(figsize=(6.4, 3.8))
g8 = df[df.cfg == "M=8 (full row)"]
edges = np.arange(-65, 45, 5)
ctr = (edges[:-1] + edges[1:]) / 2
for m in METHODS:
    g = g8[g8.method == m]
    med = [np.nanmedian(np.abs(g.err[(g.theta >= lo) & (g.theta < hi)])) if ((g.theta >= lo) & (g.theta < hi)).sum() > 30 else np.nan
           for lo, hi in zip(edges[:-1], edges[1:])]
    a.plot(ctr, med, "--" if m == "DML" else "-", marker="o", ms=3, color=ps.METHOD_COLOR[m], lw=1.5, label=LABEL[m])
a.set_yscale("log")
a.set_xlabel("true angle θ (degrees)")
a.set_ylabel("median |error| (degrees)")
a.legend(ncol=2, fontsize=8)
ps.save(fig, os.path.join(FIG, "dich_err_vs_angle.png"))

# ---------------------------------------------------------------- Fig C: estimate vs truth scatter (M = 8)
fig, axs = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey=True)
for a, m in zip(axs.flat, METHODS):
    g = g8[g8.method == m]
    a.plot(g.theta, g.est, ".", ms=1, alpha=0.25, color=ps.METHOD_COLOR[m])
    a.plot([-90, 90], [-90, 90], color=ps.INK, lw=0.8)
    a.set_title("%s (median %.1f°)" % (LABEL[m], np.nanmedian(np.abs(g.err))), fontsize=9)
    a.set_xlim(-70, 50)
    a.set_ylim(-90, 90)
axs.flat[-1].axis("off")
for a in axs[1]:
    a.set_xlabel("true θ (°)")
for a in axs[:, 0]:
    a.set_ylabel("estimate (°)")
ps.save(fig, os.path.join(FIG, "dich_scatter.png"))

# ---------------------------------------------------------------- Fig D: spectra for one datapoint (M = 8)
D = dc.load_cache(DSET, RUN)
spec = dc.load_spec(DSET)
grid = dc.antenna_grid(spec)
arr = np.asarray(spec["antennas"][0]["location"], float)
P = D["tachy"]
ok = np.all(np.isfinite(P), 1) & (np.abs(P).sum(1) > 0) & (P[:, 0] < -0.5)
idx_valid = np.where(ok)[0]
theta = df[(df.cfg == "M=8 (full row)") & (df.method == "MUSIC")].theta.to_numpy()
# a representative point: true angle near -30 deg and EVERY plotted method's error within 1 deg of
# that method's own overall median error (so the example is typical, not a best case)
near = np.abs(theta + 30) < 3
for m in ("DAS", "Capon", "MUSIC", "MinNorm", "Root-MUSIC"):
    e_m = np.abs(df[(df.cfg == "M=8 (full row)") & (df.method == m)].err.to_numpy())
    near &= np.abs(e_m - np.nanmedian(e_m)) < 1.0
cand = np.where(near)[0]
lines.append("\nRepresentative-point candidates: %d" % len(cand))
k = cand[len(cand) // 2]
R32 = D["R"][idx_valid[k]]
R = sum(R32[np.ix_(grid[r], grid[r])] for r in range(4)) / 4
v = P[idx_valid[k]] - arr
th_true = np.rad2deg(np.arcsin(v @ U_ROW / np.linalg.norm(v)))
G = st.THETA_GRID
fig, a = plt.subplots(figsize=(6.4, 3.8))
for m, s in (("DAS", est.das(R)), ("Capon", est.capon(R)), ("MUSIC", est.music(R, 1)), ("MinNorm", est.minnorm(R, 1) ** 2)):
    a.plot(G, 10 * np.log10(s / s.max()), color=ps.METHOD_COLOR[m], lw=1.6, label=LABEL[m])
a.axvline(th_true, color=ps.INK, ls="--", lw=1, label="true θ = %.1f°" % th_true)
rm = est.root_music(R, 1)[0]
lp = est.lp_roots(R, 1)[0]
a.axvline(rm, color=ps.METHOD_COLOR["Root-MUSIC"], ls=":", lw=1.4, label="Root-MUSIC %.1f°" % rm)
a.axvline(lp, color=ps.METHOD_COLOR["LP (Pisarenko)"], ls=":", lw=1.4, label="LP %.1f°" % lp)
a.set_xlim(-90, 90)
a.set_ylim(-40, 2)
a.set_xlabel("look angle θ (degrees)")
a.set_ylabel("normalised spectrum (dB)")
a.legend(fontsize=7.5, ncol=2, loc="lower center")
ps.save(fig, os.path.join(FIG, "dich_spectra.png"))
lines.append("\nSpectrum example: datapoint %d, true θ = %.2f°, distance %.2f m; Root-MUSIC %.2f°, LP %.2f°, "
             "peaks: DAS %.2f, Capon %.2f, MUSIC %.2f, MinNorm %.2f" % (
                 idx_valid[k], th_true, np.linalg.norm(v), rm, lp, est.peaks(est.das(R), 1)[0],
                 est.peaks(est.capon(R), 1)[0], est.peaks(est.music(R, 1), 1)[0], est.peaks(est.minnorm(R, 1), 1)[0]))
w = np.linalg.eigvalsh(R)[::-1]
lines.append("Eigenvalues (dB re largest): " + ", ".join("%.1f" % x for x in 10 * np.log10(w / w[0])))

open(os.path.join(OUT, "e12_report_figures.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

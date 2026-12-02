"""E13 - extra figures for the IEEE project report.

Synthetic (lambda/2 ULA, M = 8, generated from x = A s + n), methods of the report only
(conventional, Capon, LP, ML, MUSIC, Root-MUSIC, Min-Norm; no ESPRIT):
  S5  probability of resolution vs SNR, two sources 8 deg apart (inside the conventional beamwidth)
  S6  RMSE vs SNR for one source, against the stochastic CRB
  S7  all methods on one two-source realisation
Real (DICHASUS 015x run 0152):
  array layout, room map coloured by error, estimate-vs-truth scatter (from E12), eigenvalue profile
  and orthogonality histogram.
Writes figures to ../DoA_Report/figures/ and numbers to results/e13_report_extra.md.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

import dichasus as dc
import estimators as est
import metrics as mt
import plotstyle as ps
import sim
import steering as st

plt = ps.plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "report", "figures")
LABEL = {"DAS": "Conventional", "Capon": "Capon", "LP (Pisarenko)": "LP", "DML": "ML",
         "MUSIC": "MUSIC", "Root-MUSIC": "Root-MUSIC", "MinNorm": "Min-Norm"}
ORDER = ["DAS", "Capon", "LP (Pisarenko)", "DML", "MUSIC", "Root-MUSIC", "MinNorm"]
lines = ["# E13 extra report figures\n"]
rng = np.random.default_rng(2026)

# ====================================================================== synthetic
M, N = 8, 100
st.M = M
st.configure(alpha=0.5, sign=1)


def estimate(m, R, d):
    if m == "DAS":
        return est.peaks(est.das(R), d)
    if m == "Capon":
        return est.peaks(est.capon(R), d)
    if m == "MUSIC":
        return est.peaks(est.music(R, d), d)
    if m == "MinNorm":
        return est.peaks(est.minnorm(R, d), d)
    if m == "Root-MUSIC":
        return est.root_music(R, d)
    if m == "LP (Pisarenko)":
        return est.lp_roots(R, d)
    if m == "DML":
        return est.dml(R, d)


# --- S5 resolution vs SNR
TH2 = [0.0, 8.0]
snrs = np.arange(-10, 21, 5)
T5 = 150
pres = {m: [] for m in ORDER}
for snr in snrs:
    hits = {m: 0 for m in ORDER}
    for _ in range(T5):
        R = sim.cov(sim.snapshots(TH2, snr, N, rng))
        for m in ORDER:
            e = estimate(m, R, 2)
            hits[m] += mt.resolved(e, TH2) if len(e) == 2 else 0
    for m in ORDER:
        pres[m].append(hits[m] / T5)
lines.append("## S5 P(resolution), M=8, N=100, sources 0 and 8 deg, %d trials\n" % T5)
lines.append("| SNR (dB) | " + " | ".join(LABEL[m] for m in ORDER) + " |")
lines.append("|" + "---|" * (len(ORDER) + 1))
for i, snr in enumerate(snrs):
    lines.append("| %d | %s |" % (snr, " | ".join("%.2f" % pres[m][i] for m in ORDER)))
fig, a = plt.subplots(figsize=(6.4, 3.8))
for m in ORDER:
    a.plot(snrs, pres[m], "--" if m == "DML" else "-", marker="o", ms=4, color=ps.METHOD_COLOR[m], lw=1.6, label=LABEL[m])
a.set_xlabel("SNR per element (dB)")
a.set_ylabel("probability of resolution")
a.set_ylim(-0.03, 1.03)
a.legend(fontsize=8, ncol=2, loc="center right")
ps.save(fig, os.path.join(FIG, "sim_resolution.png"))

# --- S6 RMSE vs SNR, one source, vs CRB
TH1 = 20.0
snrs6 = np.arange(-15, 21, 5)
T6 = 200
rmse = {m: [] for m in ORDER}
for snr in snrs6:
    err = {m: [] for m in ORDER}
    for _ in range(T6):
        R = sim.cov(sim.snapshots([TH1], snr, N, rng))
        for m in ORDER:
            e = estimate(m, R, 1)
            err[m].append(e[0] - TH1 if len(e) else np.nan)
    for m in ORDER:
        rmse[m].append(np.sqrt(np.nanmean(np.square(err[m]))))
crb = [mt.crb_single_source_deg(TH1, 10 ** (s / 10), N, M=M, alpha=0.5) for s in snrs6]
lines.append("\n## S6 RMSE (deg), M=8, N=100, theta=20 deg, %d trials\n" % T6)
lines.append("| SNR (dB) | CRB | " + " | ".join(LABEL[m] for m in ORDER) + " |")
lines.append("|" + "---|" * (len(ORDER) + 2))
for i, snr in enumerate(snrs6):
    lines.append("| %d | %.3f | %s |" % (snr, crb[i], " | ".join("%.3f" % rmse[m][i] for m in ORDER)))
fig, a = plt.subplots(figsize=(6.4, 3.8))
for m in ORDER:
    a.plot(snrs6, rmse[m], "--" if m == "DML" else "-", marker="o", ms=4, color=ps.METHOD_COLOR[m], lw=1.6, label=LABEL[m])
a.plot(snrs6, crb, color=ps.INK, lw=1.4, ls=":", label="CRB")
a.set_yscale("log")
a.set_xlabel("SNR per element (dB)")
a.set_ylabel("RMSE (degrees)")
a.legend(fontsize=8, ncol=2)
ps.save(fig, os.path.join(FIG, "sim_rmse_crb.png"))

# --- S7 one realisation, all methods
TH7 = [-20.0, 15.0]
R = sim.cov(sim.snapshots(TH7, 5, N, np.random.default_rng(7)))
G = st.THETA_GRID
fig, a = plt.subplots(figsize=(6.4, 3.8))
for m, s in (("DAS", est.das(R)), ("Capon", est.capon(R)), ("MUSIC", est.music(R, 2)), ("MinNorm", est.minnorm(R, 2) ** 2)):
    a.plot(G, 10 * np.log10(s / s.max()), color=ps.METHOD_COLOR[m], lw=1.5, label=LABEL[m])
for t in TH7:
    a.axvline(t, color=ps.INK, ls="--", lw=0.9)
ys = {"Root-MUSIC": -44, "LP (Pisarenko)": -48, "DML": -52}
s7 = {}
for m in ("Root-MUSIC", "LP (Pisarenko)", "DML"):
    e = estimate(m, R, 2)
    s7[m] = e
    a.plot(e, [ys[m]] * len(e), "v", ms=7, color=ps.METHOD_COLOR[m], label=LABEL[m] + " (estimates)")
for m in ("DAS", "Capon", "MUSIC", "MinNorm"):
    s7[m] = estimate(m, R, 2)
a.set_xlim(-90, 90)
a.set_ylim(-55, 3)
a.set_xlabel("angle θ (degrees)")
a.set_ylabel("normalised spectrum (dB)")
a.legend(fontsize=7, ncol=2, loc="lower left")
ps.save(fig, os.path.join(FIG, "sim_all_methods.png"))
lines.append("\n## S7 one realisation, true -20 / 15 deg, 5 dB, N=100, M=8\n")
for m in ORDER:
    lines.append("- %s: %s" % (LABEL[m], ", ".join("%.2f" % x for x in s7[m])))

# ====================================================================== real data
st.configure(alpha=0.5, sign=-1)
DSET = os.path.join(dc.DDIR, "015x")
D = dc.load_cache(DSET, "dichasus-0152")
spec = dc.load_spec(DSET)
grid = dc.antenna_grid(spec)
arr = np.asarray(spec["antennas"][0]["location"], float)
P = D["tachy"]
ok = np.all(np.isfinite(P), 1) & (np.abs(P).sum(1) > 0) & (P[:, 0] < -0.5)
R32 = D["R"][ok]
Pv = P[ok]
df = pd.read_csv(os.path.join(OUT, "e10_dichasus_estimates.csv.gz"))
g8 = df[df.cfg == "M=8 (full row)"]
theta = g8[g8.method == "MUSIC"].theta.to_numpy()
err_mu = np.abs(g8[g8.method == "MUSIC"].err.to_numpy())

# --- array layout
fig, a = plt.subplots(figsize=(6.4, 3.0))
for r in range(4):
    for c in range(8):
        used4 = 2 <= c <= 5
        a.add_patch(plt.Rectangle((c - 0.38, 3 - r - 0.38), 0.76, 0.76, fc="#dbe7f6" if used4 else "#f1f0ec",
                                  ec=ps.SLOTS[0] if used4 else ps.GRAY, lw=1.2))
        a.text(c, 3 - r, str(grid[r, c]), ha="center", va="center", fontsize=9)
a.annotate("", xy=(7.6, -0.85), xytext=(-0.6, -0.85), arrowprops=dict(arrowstyle="->", color=ps.INK))
a.text(3.5, -1.2, "row = 8-element ULA, spacing 0.118 m = λ/2 (column index 1…8)", ha="center", fontsize=8.5)
a.text(8.0, 1.5, "4 identical rows:\none 8×8 R per row,\nthen averaged", ha="left", va="center", fontsize=8)
a.set_xlim(-0.8, 10.4)
a.set_ylim(-1.5, 3.6)
a.set_aspect("equal")
a.axis("off")
ps.save(fig, os.path.join(FIG, "dich_array.png"))

# --- room map coloured by MUSIC error
fig, a = plt.subplots(figsize=(6.4, 4.6))
o = np.argsort(err_mu)
sc = a.scatter(Pv[o, 1], Pv[o, 0], c=np.log10(np.clip(err_mu[o], 0.05, 90)), s=2, cmap="viridis", vmin=-1, vmax=np.log10(60))
cb = fig.colorbar(sc, ax=a, ticks=np.log10([0.1, 0.3, 1, 3, 10, 30]))
cb.ax.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
cb.set_label("MUSIC |error| (degrees)")
a.plot([arr[1] - 0.47, arr[1] + 0.47], [arr[0], arr[0]], color="#c0392b", lw=4, solid_capstyle="butt")
a.annotate("array (faces −x)", xy=(arr[1], arr[0]), xytext=(arr[1] + 0.8, arr[0] - 0.6), fontsize=8.5,
           arrowprops=dict(arrowstyle="->", color=ps.INK2))
a.set_xlabel("y (m)")
a.set_ylabel("x (m)")
a.set_aspect("equal")
ps.save(fig, os.path.join(FIG, "dich_room.png"))

# --- eigenvalue profile + orthogonality
R8 = sum(R32[:, grid[r]][:, :, grid[r]] for r in range(4)) / 4
w, V = np.linalg.eigh(R8)
w = w[:, ::-1].real
wdb = 10 * np.log10(w / w[:, :1])
En = V[:, :, :-1][:, :, ::-1]          # 7 smallest-eigenvalue vectors (d = 1)
a_true = st.steer(theta, 8).T           # (K, 8)
a_rand = st.steer(rng.uniform(-90, 90, len(theta)), 8).T
orth_t = np.sum(np.abs(np.einsum("km,kmn->kn", a_true.conj(), En)) ** 2, 1) / 8
orth_r = np.sum(np.abs(np.einsum("km,kmn->kn", a_rand.conj(), En)) ** 2, 1) / 8
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
a = ax[0]
q = np.percentile(wdb, [10, 50, 90], axis=0)
k = np.arange(1, 9)
a.fill_between(k, q[0], q[2], color=ps.SLOTS[0], alpha=0.2, label="10–90 % range")
a.plot(k, q[1], "o-", color=ps.SLOTS[0], label="median")
a.set_xlabel("eigenvalue index")
a.set_ylabel("eigenvalue / largest (dB)")
a.set_title("(a) eigenvalues of R (M = 8)")
a.legend(fontsize=8)
a = ax[1]
bins = np.linspace(0, 1.02, 52)
a.hist(orth_r, bins=bins, color=ps.GRAY, alpha=0.6, label="random angle (median %.2f)" % np.median(orth_r))
a.hist(orth_t, bins=bins, color=ps.SLOTS[2], alpha=0.75, label="true angle (median %.2f)" % np.median(orth_t))
a.set_xlabel(r"$a^H E_N E_N^H a / M$")
a.set_ylabel("number of records")
a.set_title("(b) orthogonality check")
a.legend(fontsize=8)
ps.save(fig, os.path.join(FIG, "dich_eig_orth.png"))
lines.append("\n## Real data diagnostics (M = 8)\n")
lines.append("median eigenvalues (dB re largest): " + ", ".join("%.1f" % x for x in q[1]))
lines.append("orthogonality median true %.3f, random %.3f" % (np.median(orth_t), np.median(orth_r)))
lines.append("room extent x %.1f..%.1f m, y %.1f..%.1f m" % (Pv[:, 0].min(), Pv[:, 0].max(), Pv[:, 1].min(), Pv[:, 1].max()))

open(os.path.join(OUT, "e13_report_extra.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

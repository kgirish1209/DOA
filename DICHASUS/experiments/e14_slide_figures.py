"""E14 - clean, slide-sized figures for the 11-slide Beamer deck (template style: blue/orange, sans).

All synthetic figures are re-simulated here (lambda/2 ULA); real-data figures are redrawn from E10's
results and the DICHASUS covariance cache.  Each figure is drawn at its final size on the slide, so
fonts are real 8-9 pt.  Output: ../DoA_Report/beamer/figs/*.pdf, numbers in results/e14_slide_figures.md
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dichasus as dc
import estimators as est
import metrics as mt
import sim
import steering as st

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "slides", "figs")
RES = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)

BLUE, ORANGE, PEACH, INK, GREY, LGREY = "#3C6EB4", "#E8935A", "#F6C9A8", "#222222", "#8A8F98", "#C9CDD3"
NAVY, TEAL, PURPLE = "#1F3A66", "#2A9D8F", "#8A6BB8"
COL = {"Conventional": GREY, "Capon": ORANGE, "LP": LGREY, "ML": NAVY, "MUSIC": BLUE,
       "Root-MUSIC": TEAL, "Min-Norm": PURPLE}
CM = 1 / 2.54
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#555555", "axes.linewidth": 0.7, "axes.grid": True,
    "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "lines.linewidth": 1.4, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
G = st.THETA_GRID
notes = ["# E14 slide figures (numbers quoted on the slides)\n"]


def db(s):
    s = np.asarray(s, float)
    return 10 * np.log10(s / s.max())


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


st.configure(alpha=0.5, sign=1)

# ------------------------------------------------------------------ 1. DAS vs Capon, M = 8, 10 dB
st.M = 8
R = sim.cov(sim.snapshots([-5.0, 5.0], 10, 200, np.random.default_rng(3)))
fig, a = plt.subplots(figsize=(8.0 * CM, 5.0 * CM))
a.plot(G, db(est.das(R)), color=GREY, label="Conventional")
a.plot(G, db(est.capon(R)), color=ORANGE, label="Capon (MVDR)")
for t in (-5, 5):
    a.axvline(t, color=INK, ls=(0, (3, 2)), lw=0.8)
a.set_xlim(-60, 60); a.set_ylim(-30, 2)
a.set_xlabel("angle θ (deg)"); a.set_ylabel("spectrum (dB)")
a.legend(loc="lower center", ncol=2)
save(fig, "das_capon")
pk_das = est.peaks(est.das(R), 2); pk_cap = est.peaks(est.capon(R), 2)
notes.append("DAS vs Capon (M=8, 10 dB, N=200, true -5/5): DAS peaks %s, Capon peaks %s" % (pk_das, pk_cap))

# ------------------------------------------------------------------ 2. MUSIC vs ML, M = 4
st.M = 4
R = sim.cov(sim.snapshots([-20.0, 20.0], 10, 200, np.random.default_rng(11)))
mu = est.music(R, 2); ml = est.dml(R, 2); pm = est.peaks(mu, 2)
fig, a = plt.subplots(figsize=(8.0 * CM, 5.0 * CM))
a.plot(G, db(mu), color=BLUE, label="MUSIC spectrum")
for i, t in enumerate(ml):
    a.axvline(t, color=ORANGE, lw=1.3, ls=(0, (5, 2)), label="ML estimates" if i == 0 else None)
for i, t in enumerate((-20, 20)):
    a.plot([t], [1.0], "v", color=INK, ms=5, label="true DOA" if i == 0 else None)
a.set_xlim(-90, 90); a.set_ylim(-62, 3)
a.set_xlabel("angle θ (deg)"); a.set_ylabel("spectrum (dB)")
a.legend(loc="lower center", ncol=3, columnspacing=0.8, handlelength=1.6)
save(fig, "music_ml")
notes.append("MUSIC vs ML (M=4, 10 dB, N=200, true -20/20): MUSIC %s, ML %s" % (np.round(pm, 2), np.round(ml, 2)))

# ------------------------------------------------------------------ 3. MUSIC vs Min-Norm, close sources
st.M = 8
TH, N = [0.0, 3.0], 50
res = {}
for snr in (30, 10):
    rng = np.random.default_rng(5)
    hit = {"MUSIC": 0, "Min-Norm": 0}
    for _ in range(200):
        R = sim.cov(sim.snapshots(TH, snr, N, rng))
        hit["MUSIC"] += mt.resolved(est.peaks(est.music(R, 2), 2), TH)
        hit["Min-Norm"] += mt.resolved(est.peaks(est.minnorm(R, 2), 2), TH)
    res[snr] = {k: v / 2 for k, v in hit.items()}
fig, axs = plt.subplots(1, 2, figsize=(8.2 * CM, 4.6 * CM), sharey=True)
rng = np.random.default_rng(9)
for k in range(12):
    R = sim.cov(sim.snapshots(TH, 10, N, rng))
    axs[0].plot(G, db(est.music(R, 2)), color=BLUE, lw=0.7, alpha=0.75)
    axs[1].plot(G, db(est.minnorm(R, 2) ** 2), color=PURPLE, lw=0.7, alpha=0.75)
for a, ttl in zip(axs, ("MUSIC: %d %% resolved" % res[10]["MUSIC"], "Min-Norm: %d %% resolved" % res[10]["Min-Norm"])):
    for t in TH:
        a.axvline(t, color=INK, ls=(0, (3, 2)), lw=0.7)
    a.set_xlim(-12, 15); a.set_ylim(-40, 2); a.set_title(ttl); a.set_xlabel("angle θ (deg)")
axs[0].set_ylabel("spectrum (dB)")
fig.tight_layout(w_pad=0.6)
save(fig, "music_minnorm")
notes.append("MUSIC vs Min-Norm (M=8, N=50, sources 0/3 deg, 200 trials): 30 dB %s; 10 dB %s" % (res[30], res[10]))

# ------------------------------------------------------------------ 4. Root-MUSIC roots in the z-plane
st.M = 8
R = sim.cov(sim.snapshots([-20.0, 15.0], 10, 200, np.random.default_rng(4)))
th_rm, sel, inside = est.root_music(R, 2, return_roots=True)
En = est.noise_subspace(R, 2)
C = En @ En.conj().T
allz = np.roots(np.array([np.trace(C, offset=k) for k in range(7, -8, -1)]))
fig, a = plt.subplots(figsize=(5.2 * CM, 5.2 * CM))
tt = np.linspace(0, 2 * np.pi, 400)
a.plot(np.cos(tt), np.sin(tt), color=INK, lw=0.9)
a.axhline(0, color=LGREY, lw=0.6); a.axvline(0, color=LGREY, lw=0.6)
other = np.array([z for z in allz if np.min(np.abs(z - sel)) > 1e-6 and np.min(np.abs(z - 1 / np.conj(sel))) > 1e-6])
a.plot(other.real, other.imag, "x", color=GREY, ms=5, mew=1.1, label="spurious roots")
mir = 1 / np.conj(sel)
a.plot(sel.real, sel.imag, "o", color=ORANGE, ms=5, label="selected roots")
for z in sel:
    a.plot([0, z.real], [0, z.imag], color=ORANGE, lw=0.7, ls=(0, (3, 2)))
a.set_aspect("equal"); a.grid(False)
lim = max(1.35, np.max(np.abs(np.r_[other.real, other.imag])) + 0.1)
a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
a.set_xlabel("Re z"); a.set_ylabel("Im z")
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=6.5, handletextpad=0.3)
save(fig, "rootmusic_z")
notes.append("Root-MUSIC (M=8, 10 dB, N=200, true -20/15): estimates %s, |z| of selected %s"
             % (np.round(th_rm, 2), np.round(np.abs(sel), 3)))

# ------------------------------------------------------------------ 5. resolution vs SNR (re-simulated)
st.M = 8
TH2, N2, T = [0.0, 8.0], 100, 150
snrs = np.arange(-10, 21, 5)
fns = {"Conventional": lambda R: est.peaks(est.das(R), 2), "Capon": lambda R: est.peaks(est.capon(R), 2),
       "LP": lambda R: est.lp_roots(R, 2), "ML": lambda R: est.dml(R, 2),
       "MUSIC": lambda R: est.peaks(est.music(R, 2), 2), "Root-MUSIC": lambda R: est.root_music(R, 2),
       "Min-Norm": lambda R: est.peaks(est.minnorm(R, 2), 2)}
pr = {m: [] for m in fns}
rng = np.random.default_rng(2026)
for snr in snrs:
    h = {m: 0 for m in fns}
    for _ in range(T):
        R = sim.cov(sim.snapshots(TH2, snr, N2, rng))
        for m, f in fns.items():
            e = f(R)
            h[m] += mt.resolved(e, TH2) if len(e) == 2 else 0
    for m in fns:
        pr[m].append(100 * h[m] / T)
fig, a = plt.subplots(figsize=(8.0 * CM, 5.2 * CM))
for m in fns:
    a.plot(snrs, pr[m], marker="o", ms=3, color=COL[m], lw=1.3, ls="--" if m == "ML" else "-", label=m)
a.set_xlabel("SNR per element (dB)"); a.set_ylabel("resolved (%)"); a.set_ylim(-4, 104)
a.legend(ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.42))
save(fig, "resolution")
notes.append("Resolution vs SNR (M=8, N=100, 0/8 deg, %d trials), percent resolved:" % T)
notes.append("SNR " + " ".join("%5d" % s for s in snrs))
for m in fns:
    notes.append("%-12s %s" % (m, " ".join("%5.0f" % v for v in pr[m])))

# ------------------------------------------------------------------ 6. real data: accuracy bars
df = pd.read_csv(os.path.join(RES, "e10_dichasus_estimates.csv.gz"))
MAP = {"DAS": "Conventional", "Capon": "Capon", "LP (Pisarenko)": "LP", "DML": "ML", "MUSIC": "MUSIC",
       "Root-MUSIC": "Root-MUSIC", "MinNorm": "Min-Norm"}
g8 = df[df.cfg == "M=8 (full row)"]
med = {MAP[k]: np.nanmedian(np.abs(g8[g8.method == k].err)) for k in MAP}
order = sorted(med, key=lambda m: med[m])
fig, a = plt.subplots(figsize=(7.6 * CM, 5.0 * CM))
cap = 5.0
for i, m in enumerate(order):
    v = med[m]
    c = BLUE if v < 2.1 else (ORANGE if m != "LP" else PEACH)
    a.barh(i, min(v, cap), color=c, height=0.62)
    a.text(min(v, cap) + 0.08, i, "%.2f°" % v + ("  (off scale)" if v > cap else ""), va="center", fontsize=7.5)
a.set_yticks(range(len(order))); a.set_yticklabels(order); a.invert_yaxis()
a.set_xlim(0, 7.0); a.set_xlabel("median |error| (deg), M = 8"); a.grid(axis="y", visible=False)
save(fig, "real_accuracy")

# ------------------------------------------------------------------ 7. real data: error vs angle
edges = np.arange(-65, 45, 5); ctr = (edges[:-1] + edges[1:]) / 2
fig, a = plt.subplots(figsize=(7.8 * CM, 5.0 * CM))
for k, lab in (("DAS", "Conventional = ML"), ("MUSIC", "MUSIC"), ("Capon", "Capon"), ("LP (Pisarenko)", "LP")):
    gg = g8[g8.method == k]
    md = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (gg.theta >= lo) & (gg.theta < hi)
        md.append(np.nanmedian(np.abs(gg.err[s])) if s.sum() > 30 else np.nan)
    c = {"DAS": GREY, "MUSIC": BLUE, "Capon": ORANGE, "LP (Pisarenko)": LGREY}[k]
    a.plot(ctr, md, marker="o", ms=2.6, color=c, label=lab)
a.set_yscale("log"); a.set_xlabel("true angle θ (deg)"); a.set_ylabel("median |error| (deg)")
a.legend(ncol=2, loc="upper center")
a.set_ylim(0.3, 200)
save(fig, "real_err_angle")

# ------------------------------------------------------------------ 8. real data: eigenvalues + orthogonality
st.configure(alpha=0.5, sign=-1)
DSET = os.path.join(dc.DDIR, "015x")
D = dc.load_cache(DSET, "dichasus-0152")
spec = dc.load_spec(DSET); grid = dc.antenna_grid(spec)
P = D["tachy"]; ok = np.all(np.isfinite(P), 1) & (np.abs(P).sum(1) > 0) & (P[:, 0] < -0.5)
R32 = D["R"][ok]
R8 = sum(R32[:, grid[r]][:, :, grid[r]] for r in range(4)) / 4
w, V = np.linalg.eigh(R8)
wdb = 10 * np.log10(w[:, ::-1].real / w[:, -1:].real)
theta = g8[g8.method == "MUSIC"].theta.to_numpy()
En = V[:, :, :-1]
a_t = st.steer(theta, 8).T
a_r = st.steer(np.random.default_rng(0).uniform(-90, 90, len(theta)), 8).T
o_t = np.sum(np.abs(np.einsum("km,kmn->kn", a_t.conj(), En)) ** 2, 1) / 8
o_r = np.sum(np.abs(np.einsum("km,kmn->kn", a_r.conj(), En)) ** 2, 1) / 8
fig, axs = plt.subplots(1, 2, figsize=(8.0 * CM, 4.4 * CM))
q = np.percentile(wdb, [10, 50, 90], axis=0); k = np.arange(1, 9)
axs[0].fill_between(k, q[0], q[2], color=BLUE, alpha=0.18, lw=0)
axs[0].plot(k, q[1], "o-", color=BLUE, ms=3)
axs[0].set_xticks(range(1, 9)); axs[0].set_xlabel("eigenvalue index"); axs[0].set_ylabel(r"dB below $\lambda_1$"); axs[0].set_title(r"Eigenvalues of $\hat{R}$")
bins = np.linspace(0, 1.02, 35)
axs[1].hist(o_r, bins=bins, color=LGREY, label="random θ")
axs[1].hist(o_t, bins=bins, color=ORANGE, alpha=0.85, label="true θ")
axs[1].set_title(r"$a^H E_N E_N^H a\,/\,M$"); axs[1].set_yticks([]); axs[1].legend(loc="upper left")
fig.tight_layout(w_pad=0.8)
save(fig, "real_eig_orth")
notes.append("Real data: median eigenvalues dB %s; orthogonality true %.3f random %.3f"
             % (np.round(q[1], 1), np.median(o_t), np.median(o_r)))
notes.append("Real data medians M=8: " + ", ".join("%s %.2f" % (m, med[m]) for m in order))

open(os.path.join(RES, "e14_slide_figures.md"), "w", encoding="utf-8").write("\n".join(notes) + "\n")
print("\n".join(notes))

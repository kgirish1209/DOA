"""DoA estimators from the mid-eval slides, all driven by a sample covariance R (M x M).

Spectral methods return a spectrum over steering.THETA_GRID; `peaks()` picks the d largest
local maxima.  Root methods return angles directly.  Every function takes an optional
`A` (M x G steering matrix over `grid`) so experiments can swap in a calibrated or
non-uniform manifold.

    DAS      slide 14  P = a^H R a / M^2
    Capon    slides 15-17  P = 1 / (a^H R^-1 a)
    LP       slides 20-21  min-eigenvector polynomial roots (Pisarenko-style, as the slide states)
    DML      slides 23-24  max_theta tr{P_A(theta) R}   (d = 1: 1-D scan; d = 2: 2-D grid + refine)
    SML      (extra, A6)  min log det(A Rs A^H + s2 I), concentrated stochastic ML
    MUSIC    slides 25-28  P = 1 / (a^H E_N E_N^H a), plus Root-MUSIC
    MinNorm  slides 30-33  w = E_N E_N^H p1 / (p1^H E_N E_N^H p1),  P = 1 / |w^H a|
    ESPRIT   (extra) TLS-ESPRIT
"""
from __future__ import annotations

import numpy as np

import steering as st

GRID = st.THETA_GRID


def _A(A, grid, m):
    if A is None:
        return st.steer(grid, m)
    return A


def eig_sorted(R):
    """Eigen-decomposition with eigenvalues in DESCENDING order."""
    w, V = np.linalg.eigh(R)
    return w[::-1].real, V[:, ::-1]


def noise_subspace(R, d):
    _, V = eig_sorted(R)
    return V[:, d:]


# ---------------------------------------------------------------- spectral methods
def das(R, A=None, grid=GRID):
    A = _A(A, grid, R.shape[0])
    return np.real(np.einsum("mg,mn,ng->g", A.conj(), R, A)) / R.shape[0] ** 2


def capon(R, A=None, grid=GRID, loading=0.0):
    A = _A(A, grid, R.shape[0])
    M = R.shape[0]
    Rl = R + loading * np.real(np.trace(R)) / M * np.eye(M)
    Ri = np.linalg.inv(Rl)
    return 1.0 / np.real(np.einsum("mg,mn,ng->g", A.conj(), Ri, A))


def music(R, d, A=None, grid=GRID):
    A = _A(A, grid, R.shape[0])
    En = noise_subspace(R, d)
    proj = En.conj().T @ A
    return 1.0 / np.sum(np.abs(proj) ** 2, axis=0)


def minnorm_weight(R, d):
    En = noise_subspace(R, d)
    P = En @ En.conj().T
    return P[:, 0] / np.real(P[0, 0])  # = E_N E_N^H p1 / (p1^H E_N E_N^H p1)


def minnorm(R, d, A=None, grid=GRID):
    A = _A(A, grid, R.shape[0])
    w = minnorm_weight(R, d)
    return 1.0 / np.abs(w.conj() @ A)  # slide 33 uses |w^H a| (not squared); peak locations identical


def peaks(spec, d, grid=GRID):
    """Angles of the d largest local maxima (fewer if the spectrum has fewer maxima)."""
    s = np.asarray(spec)
    loc = list(np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1)
    # grid end-points count as maxima if the spectrum rises towards them (so that DML d=1 == DAS)
    if s[0] > s[1]:
        loc.append(0)
    if s[-1] > s[-2]:
        loc.append(len(s) - 1)
    loc = np.array(loc, int)
    top = loc[np.argsort(s[loc])[::-1][:d]]
    return np.sort(grid[top])


# ---------------------------------------------------------------- root methods
def _poly_from_vector(v):
    """v^H a(z) = sum_m conj(v_m) z^m ; numpy.roots wants the highest power first."""
    return np.roots(v.conj()[::-1])


def _on_arc(z):
    return np.abs(np.angle(z)) <= st.PHYS_ARC


def _pick_roots(z, d):
    """Choose the d roots closest to the unit circle, preferring roots on the physical arc
    |angle z| <= 0.4 pi; off-arc roots are used only if there are not enough on-arc roots
    (they then map to NaN = failure)."""
    z = z[np.isfinite(z)]
    key = np.abs(np.abs(z) - 1) + 10.0 * (~_on_arc(z))
    return z[np.argsort(key)[:d]]


def closest_root_off_arc(z_all, d=1):
    """Diagnostic for 5.5: is the root nearest the unit circle outside the physical arc?"""
    z = z_all[np.isfinite(z_all)]
    return bool(~_on_arc(z[np.argmin(np.abs(np.abs(z) - 1))]))


def root_music(R, d, return_roots=False):
    M = R.shape[0]
    En = noise_subspace(R, d)
    C = En @ En.conj().T
    # a^H C a = sum_k c_k z^k  with c_k = sum of the k-th diagonal, k = -(M-1)..(M-1)
    coeffs = np.array([np.trace(C, offset=k) for k in range(M - 1, -M, -1)])
    z = np.roots(coeffs)
    inside = z[np.abs(z) <= 1 + 1e-12]
    sel = _pick_roots(inside, d)
    th = st.root_to_theta(sel)
    return (np.sort(th), sel, inside) if return_roots else np.sort(th)


def lp_roots(R, d, return_roots=False):
    """Slide 21: prediction vector = eigenvector of the minimum eigenvalue; DOAs from roots on/near
    the unit circle (with p = M-1 this is Pisarenko's method, as the readme notes)."""
    _, V = eig_sorted(R)
    v = V[:, -1]
    z = _poly_from_vector(v)
    sel = _pick_roots(z, d)
    th = st.root_to_theta(sel)
    return (np.sort(th), sel, z) if return_roots else np.sort(th)


def root_minnorm(R, d, return_roots=False):
    w = minnorm_weight(R, d)
    z = _poly_from_vector(w)
    sel = _pick_roots(z, d)
    th = st.root_to_theta(sel)
    return (np.sort(th), sel, z) if return_roots else np.sort(th)


def esprit(R, d):
    """TLS-ESPRIT on the two maximally overlapping (M-1)-element subarrays."""
    _, V = eig_sorted(R)
    Es = V[:, :d]
    E1, E2 = Es[:-1], Es[1:]
    _, _, Vh = np.linalg.svd(np.hstack([E1, E2]))
    Vt = Vh.conj().T
    V12, V22 = Vt[:d, d:], Vt[d:, d:]
    Psi = -V12 @ np.linalg.inv(V22)
    z = np.linalg.eigvals(Psi)
    th = st.root_to_theta(z)
    # if an eigenvalue phase is off the arc, clip to the nearest end-fire angle (counted as such)
    return np.sort(np.where(np.isfinite(th), th, np.sign(-st.SIGN * np.angle(z)) * 90.0))


# ---------------------------------------------------------------- maximum likelihood
def _proj(A):
    return A @ np.linalg.pinv(A)


def dml_cost(R, thetas, A_fun=None):
    A = st.steer(thetas, R.shape[0]) if A_fun is None else A_fun(thetas)
    return np.real(np.trace(_proj(A) @ R))


def dml(R, d, grid=GRID, coarse=1.0, A=None, return_surface=False):
    """Deterministic ML (slide 24, eq. 3.50): maximise tr{P_A R}.
    d = 1 -> exact 1-D scan (equals DAS for a ULA because ||a||^2 = M).
    d = 2 -> exhaustive coarse 2-D grid, then a local fine grid around the best cell."""
    M = R.shape[0]
    A = _A(A, grid, M)
    if d == 1:
        c = np.real(np.einsum("mg,mn,ng->g", A.conj(), R, A)) / np.sum(np.abs(A) ** 2, 0)
        return np.array([grid[np.argmax(c)]])
    if d != 2:
        raise NotImplementedError
    step = max(1, int(round(coarse / (grid[1] - grid[0]))))
    gi = np.arange(0, len(grid), step)
    best, surf = _dml2_grid(R, A, gi)
    i, j = best
    # refine on the fine grid in a +-coarse window
    w = step
    ii = np.arange(max(0, i - w), min(len(grid), i + w + 1))
    jj = np.arange(max(0, j - w), min(len(grid), j + w + 1))
    best2, _ = _dml2_grid(R, A, ii, jj)
    out = np.sort(grid[list(best2)])
    if return_surface:
        return out, (grid[gi], surf)
    return out


def _dml2_grid(R, A, gi, gj=None):
    """tr{P_A R} for all pairs; closed form for 2 columns."""
    gj = gi if gj is None else gj
    a1, a2 = A[:, gi], A[:, gj]
    n1 = np.real(np.sum(np.abs(a1) ** 2, 0))[:, None]
    n2 = np.real(np.sum(np.abs(a2) ** 2, 0))[None, :]
    c12 = a1.conj().T @ a2                       # a1^H a2
    r11 = np.real(np.einsum("mg,mn,ng->g", a1.conj(), R, a1))[:, None]
    r22 = np.real(np.einsum("mg,mn,ng->g", a2.conj(), R, a2))[None, :]
    r12 = a1.conj().T @ R @ a2                   # a1^H R a2
    det = n1 * n2 - np.abs(c12) ** 2
    num = n2 * r11 + n1 * r22 - 2 * np.real(c12.conj() * r12)
    with np.errstate(divide="ignore", invalid="ignore"):
        cost = np.where(det > 1e-9 * n1 * n2, num / det, -np.inf)
    # forbid i == j and keep i < j only
    I, J = np.meshgrid(gi, gj, indexing="ij")
    cost = np.where(I < J, cost, -np.inf)
    k = np.unravel_index(np.argmax(cost), cost.shape)
    return (gi[k[0]], gj[k[1]]), cost


def sml(R, d, grid=GRID, coarse=1.0):
    """Concentrated stochastic ML (extra, experiment A6): minimise log det(P_A R P_A + s2 P_perp),
    s2 = tr(P_perp R)/(M-d).  Brute-force over the coarse grid then refine (d <= 2)."""
    M = R.shape[0]

    def cost(ths):
        A = st.steer(ths, M)
        P = _proj(A)
        Pp = np.eye(M) - P
        s2 = max(np.real(np.trace(Pp @ R)) / (M - d), 1e-15)
        return np.real(np.linalg.slogdet(P @ R @ P + s2 * Pp)[1])

    if d == 1:
        c = np.array([cost([t]) for t in grid[:: max(1, int(coarse / (grid[1] - grid[0])))]])
        t0 = grid[:: max(1, int(coarse / (grid[1] - grid[0])))][np.argmin(c)]
        fine = grid[np.abs(grid - t0) <= coarse]
        return np.array([fine[np.argmin([cost([t]) for t in fine])]])
    g = np.arange(-90, 90.01, 2 * coarse)
    best = (np.inf, None)
    for i, t1 in enumerate(g):
        for t2 in g[i + 1:]:
            c = cost([t1, t2])
            if c < best[0]:
                best = (c, (t1, t2))
    t1, t2 = best[1]
    f = np.arange(-2 * coarse, 2 * coarse + 1e-9, 0.25)
    best = (np.inf, None)
    for a in f:
        for b in f:
            if t1 + a < t2 + b:
                c = cost([t1 + a, t2 + b])
                if c < best[0]:
                    best = (c, (t1 + a, t2 + b))
    return np.array(best[1])


# ---------------------------------------------------------------- convenience
SPECTRAL = {
    "DAS": lambda R, d, **k: peaks(das(R, **k), d),
    "Capon": lambda R, d, **k: peaks(capon(R, **k), d),
    "MUSIC": lambda R, d, **k: peaks(music(R, d, **k), d),
    "MinNorm": lambda R, d, **k: peaks(minnorm(R, d, **k), d),
}
ROOT = {
    "Root-MUSIC": root_music,
    "LP (Pisarenko)": lp_roots,
    "Root-MinNorm": root_minnorm,
    "ESPRIT": esprit,
}


def all_methods(include_ml=True):
    m = dict(SPECTRAL)
    m.update(ROOT)
    if include_ml:
        m["DML"] = lambda R, d: dml(R, d)
    return m

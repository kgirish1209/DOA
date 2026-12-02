"""Covariance preprocessing: gain normalisation, forward-backward averaging, spatial smoothing,
diagonal loading, calibration, SNR estimation."""
import numpy as np


def gain_normalise(R):
    """R_ij / sqrt(R_ii R_jj): removes per-channel amplitude mismatch (phase-only 'coherence' matrix).
    Works on (M,M) or (K,M,M)."""
    d = np.sqrt(np.real(np.einsum("...ii->...i", R)))
    return R / (d[..., :, None] * d[..., None, :])


def fb_average(R):
    """Forward-backward averaging: (R + J R* J) / 2."""
    M = R.shape[-1]
    J = np.eye(M)[::-1]
    return 0.5 * (R + J @ R.conj() @ J)


def spatial_smooth(R, L):
    """Forward spatial smoothing with subarrays of L elements (M-L+1 subarrays)."""
    M = R.shape[-1]
    K = M - L + 1
    return sum(R[..., k:k + L, k:k + L] for k in range(K)) / K


def fb_spatial_smooth(R, L):
    return spatial_smooth(fb_average(R), L)


def diag_load(R, eps):
    M = R.shape[-1]
    return R + eps * np.real(np.trace(R)) / M * np.eye(M)


def eig_desc(R):
    w = np.linalg.eigvalsh(R)
    return w[..., ::-1]


def snr_from_eigs(R, d=1):
    """Per-element SNR estimate from eigenvalues: noise = mean of the M-d smallest,
    signal power per source = (sum of d largest - d*noise)/(d*M)."""
    w = eig_desc(R)
    M = w.shape[-1]
    s2 = np.mean(w[..., d:], axis=-1)
    ps = (np.sum(w[..., :d], axis=-1) - d * s2) / (d * M)
    return ps / s2


def principal_vector(R):
    """Dominant eigenvector, phase-referenced to element 0 (unit norm)."""
    w, V = np.linalg.eigh(R)
    u = V[..., :, -1]
    ref = u[..., :1]
    return u * np.exp(-1j * np.angle(ref))


def fit_diag_calibration(Rs, thetas, steer_fn):
    """A16: fit per-element complex gains g (g_0 = 1) so that u ~ diag(g) a(theta).
    Least squares on principal eigenvectors: g_m = mean_k u_km / a_m(theta_k) (phase-aligned)."""
    U = principal_vector(Rs)                       # (K, M)
    Aa = steer_fn(thetas).T                        # (K, M)
    ratio = U / Aa
    ratio = ratio * np.exp(-1j * np.angle(ratio[:, :1]))
    g = np.mean(ratio / np.abs(ratio), axis=0)     # phase-only average (amplitudes handled by gain_normalise)
    return g / g[0] * np.abs(g)


def fit_full_calibration(Rs, thetas, steer_fn):
    """A9: 4x4 correction C with a_meas ~ C a(theta), least squares over captures (up to a per-capture
    complex scalar, removed by phase-referencing and normalising both vectors)."""
    U = principal_vector(Rs)
    Aa = steer_fn(thetas).T
    Aa = Aa * np.exp(-1j * np.angle(Aa[:, :1]))
    U = U / np.linalg.norm(U, axis=1, keepdims=True) * np.sqrt(U.shape[1])
    # Solve U^T = C Aa^T  ->  C = U^T pinv(Aa^T)
    return U.T @ np.linalg.pinv(Aa.T)


def apply_calibration(R, C):
    """Map measured covariance back to the ideal model: R_cal = C^-1 R C^-H."""
    Ci = np.linalg.inv(C if C.ndim == 2 else np.diag(C))
    return Ci @ R @ Ci.conj().T

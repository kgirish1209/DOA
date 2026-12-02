"""Simulator matched to the KerberosSDR hardware: M = 4, alpha = 0.2, complex AWGN."""
import numpy as np

import steering as st


def snapshots(thetas, snr_db, N, rng, powers=None, corr=0.0, coherent_rho=None, steer_err=None):
    """Return X (M x N).

    thetas        source angles (deg)
    snr_db        per-element SNR of the first source (others scaled by `powers`)
    corr          correlation coefficient between source 1 and 2 (0 = uncorrelated)
    coherent_rho  if given, source 2 = coherent_rho * source 1 (a perfect specular reflection)
    steer_err     optional (M,) complex multiplicative error on every steering vector
    """
    th = np.atleast_1d(thetas)
    d = len(th)
    A = st.steer(th)
    if steer_err is not None:
        A = steer_err[:, None] * A
    p = np.ones(d) if powers is None else np.asarray(powers, float)
    s = (rng.standard_normal((d, N)) + 1j * rng.standard_normal((d, N))) / np.sqrt(2)
    if d >= 2 and coherent_rho is not None:
        s[1] = coherent_rho * s[0] / np.sqrt(p[1]) * np.sqrt(p[0])
    elif d >= 2 and corr:
        s[1] = corr * s[0] + np.sqrt(1 - abs(corr) ** 2) * s[1]
    s = s * np.sqrt(p)[:, None]
    sig = 10 ** (snr_db / 20)
    n = (rng.standard_normal((st.M, N)) + 1j * rng.standard_normal((st.M, N))) / np.sqrt(2)
    return sig * (A @ s) + n


def cov(X):
    return X @ X.conj().T / X.shape[1]


def R_model(thetas, snr_db, powers=None, coherent_rho=None):
    """Exact (infinite-N) covariance."""
    th = np.atleast_1d(thetas)
    A = st.steer(th)
    p = np.ones(len(th)) if powers is None else np.asarray(powers, float)
    Rs = np.diag(p).astype(complex)
    if coherent_rho is not None and len(th) == 2:
        s = np.array([1, coherent_rho])
        Rs = np.outer(s, s.conj()) * p[0]
    return 10 ** (snr_db / 10) * A @ Rs @ A.conj().T + np.eye(st.M)

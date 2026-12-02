"""Error metrics, source-order matching, resolution test, Cramer-Rao bound."""
import itertools

import numpy as np

import steering as st


def match_error(est, true):
    """Signed errors after matching estimates to true angles (best permutation).
    Missing estimates -> NaN."""
    est = np.atleast_1d(np.asarray(est, float))
    true = np.atleast_1d(np.asarray(true, float))
    d = len(true)
    if len(est) < d or np.any(~np.isfinite(est)):
        est = np.concatenate([est[np.isfinite(est)], np.full(d, np.nan)])[:d]
    best = None
    for p in itertools.permutations(range(d)):
        e = est[list(p)] - true
        s = np.nansum(np.abs(e)) + 1e3 * np.sum(np.isnan(e))
        if best is None or s < best[0]:
            best = (s, e)
    return best[1]


def summary(err):
    """err: array of signed errors (deg), NaNs counted as failures."""
    e = np.asarray(err, float).ravel()
    ok = np.isfinite(e)
    a = np.abs(e[ok])
    if len(a) == 0:
        return dict(n=len(e), fail=1.0, mean_abs=np.nan, median_abs=np.nan, rmse=np.nan,
                    p25=np.nan, p75=np.nan, p90=np.nan, bias=np.nan)
    return dict(n=len(e), fail=1 - ok.mean(), mean_abs=a.mean(), median_abs=np.median(a),
                rmse=np.sqrt(np.mean(a ** 2)), p25=np.percentile(a, 25), p75=np.percentile(a, 75),
                p90=np.percentile(a, 90), bias=np.mean(e[ok]))


def resolved(est, true, tol=None):
    """Two sources resolved if both matched errors are below half the separation."""
    true = np.sort(np.asarray(true, float))
    tol = abs(true[1] - true[0]) / 2 if tol is None else tol
    e = match_error(est, true)
    return bool(np.all(np.isfinite(e)) and np.all(np.abs(e) < tol))


def crb_single_source_deg(theta_deg, snr_lin, N, M=4, alpha=st.ALPHA):
    """Stochastic CRB for one source on an M-element ULA (Stoica & Nehorai):
    var(mu) >= 6 (1 + M snr) / (N M^2 (M^2-1) snr^2);  theta via d mu/d theta = 2 pi alpha cos(theta)."""
    var_mu = 6 * (1 + M * snr_lin) / (N * M ** 2 * (M ** 2 - 1) * snr_lin ** 2)
    dmu = 2 * np.pi * alpha * np.cos(np.deg2rad(theta_deg))
    return np.rad2deg(np.sqrt(var_mu) / np.abs(dmu))

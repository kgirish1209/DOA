"""Array model for a uniform linear array (setup rules 1-3).

Default: KerberosSDR / DeepAoANet, spacing factor alpha = Delta / lambda = 0.2.
Slide 6:   mu(theta) = -(2 pi / lambda) Delta sin(theta) = -2 pi alpha sin(theta)
Slide 9:   a(theta)  = [1, e^{j mu}, e^{j 2 mu}, ...]^T

SIGN is the global sign convention (fixed from data, rule 3).  For another array (e.g. DICHASUS,
alpha = 0.5) call configure(alpha=..., sign=...) once at the start of the experiment; every
function reads ALPHA / SIGN / PHYS_ARC at CALL time, so the change applies everywhere.
"""
import numpy as np

M = 4
ALPHA = 0.2
SIGN = +1  # set from experiment e01 (see README log): +1 means mu = -2 pi alpha sin(theta) as on the slides
PHYS_ARC = 2 * np.pi * ALPHA  # |angle(z)| <= 2 pi alpha (0.4 pi for alpha = 0.2) covers ALL theta in [-90, 90]

THETA_GRID = np.linspace(-90, 90, 3601)  # 0.05 deg grid for spectral searches


def configure(alpha=None, sign=None):
    """Switch the array model (used by the DICHASUS experiments: alpha = 0.5)."""
    global ALPHA, SIGN, PHYS_ARC
    if alpha is not None:
        ALPHA = float(alpha)
        PHYS_ARC = 2 * np.pi * ALPHA if ALPHA < 0.5 else np.pi
    if sign is not None:
        SIGN = int(sign)


def mu_of(theta_deg, sign=None, alpha=None):
    s = SIGN if sign is None else sign
    a = ALPHA if alpha is None else alpha
    return -s * 2 * np.pi * a * np.sin(np.deg2rad(theta_deg))


def steer(theta_deg, m=None, sign=None, alpha=None, positions=None):
    """Steering matrix, shape (m, len(theta)).  positions = element positions in units of Delta."""
    th = np.atleast_1d(np.asarray(theta_deg, float))
    m = M if m is None else m
    pos = np.arange(m) if positions is None else np.asarray(positions, float)
    return np.exp(1j * np.outer(pos, mu_of(th, sign, alpha)))


def root_to_theta(z, sign=None, alpha=None):
    """Rule 2: theta = -arcsin(angle(z) / (2 pi alpha)) (for SIGN=+1).  NaN outside the physical arc."""
    s = SIGN if sign is None else sign
    a = ALPHA if alpha is None else alpha
    arg = -s * np.angle(z) / (2 * np.pi * a)
    out = np.full(np.shape(arg), np.nan)
    ok = np.abs(arg) <= 1
    out[ok] = np.rad2deg(np.arcsin(arg[ok]))
    return out

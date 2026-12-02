"""DICHASUS loader (no TensorFlow needed).

Reads .tfrecords files of tf.train.Example records whose features are serialized TensorProtos
(written with tf.io.serialize_tensor), applies the published REFTX phase / time-offset calibration,
and caches one 32x32 sample covariance per datapoint.

Snapshots: one DICHASUS datapoint is ONE OFDM channel measurement h[m, i] (32 antennas x 1024
subcarriers).  We form the covariance from K adjacent subcarriers around the carrier
(frequency-domain snapshots):  R = (1/K) sum_i h_i h_i^H.  With K = 128 (6.25 MHz of 50 MHz) the
wavelength varies by only +-0.25 % across the band, so a single narrowband steering vector applies.
Averaging over frequency also decorrelates multipath that has different delays (frequency smoothing).

Calibration (DICHASUS tutorial "REFTX Calibration"):
    csi = fftshift(csi, subcarrier axis)                    # index 0 = lowest frequency
    csi[m, i] *= exp(j (cpo[m] + 2 pi sto[m] i / N_sub))
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DDIR = os.path.join(ROOT, "data", "dichasus")
C0 = 299792458.0


# ---------------------------------------------------------------- minimal protobuf decoding
def _varint(b, p):
    r = s = 0
    while True:
        c = b[p]
        p += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, p
        s += 7


def _fields(b):
    """Yield (field_number, wire_type, value) for one protobuf message."""
    p, n = 0, len(b)
    while p < n:
        key, p = _varint(b, p)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, p = _varint(b, p)
        elif wt == 2:
            ln, p = _varint(b, p)
            v = b[p:p + ln]
            p += ln
        elif wt == 5:
            v = b[p:p + 4]
            p += 4
        elif wt == 1:
            v = b[p:p + 8]
            p += 8
        else:
            raise ValueError("unsupported wire type %d" % wt)
        yield f, wt, v


_DT = {1: np.float32, 2: np.float64, 3: np.int32, 9: np.int64, 8: np.complex64}


def _tensor(b):
    """Decode a serialized tensorflow.TensorProto (dtype=1, tensor_shape=2, tensor_content=4)."""
    dtype, shape, content, fvals, dvals = None, [], None, [], []
    for f, wt, v in _fields(b):
        if f == 1:
            dtype = v
        elif f == 2:
            for f2, _, v2 in _fields(v):
                if f2 == 2:  # dim
                    size = 0
                    for f3, _, v3 in _fields(v2):
                        if f3 == 1:
                            size = v3
                    shape.append(size)
        elif f == 4:
            content = v
        elif f == 5:  # float_val (packed)
            fvals = np.frombuffer(v, np.float32) if wt == 2 else [struct.unpack("<f", v)[0]]
        elif f == 6:  # double_val
            dvals = np.frombuffer(v, np.float64) if wt == 2 else [struct.unpack("<d", v)[0]]
    dt = _DT[dtype]
    if content is not None:
        a = np.frombuffer(content, dt)
    else:
        a = np.asarray(fvals if len(fvals) else dvals, dt)
    n = int(np.prod(shape)) if shape else 1
    if a.size == 1 and n > 1:
        a = np.full(n, a[0], dt)
    return a.reshape(shape) if shape else a.reshape(())


def _example(b):
    """tf.train.Example -> {name: raw feature payload (bytes for bytes_list, float for float_list)}."""
    out = {}
    for f, _, feats in _fields(b):          # Example.features = 1
        for f2, _, entry in _fields(feats):  # Features.feature (map) = 1
            key, val = None, None
            for f3, _, v3 in _fields(entry):
                if f3 == 1:
                    key = v3.decode()
                elif f3 == 2:
                    val = v3
            for f4, wt4, v4 in _fields(val):     # Feature oneof
                if f4 == 1:                      # bytes_list
                    for f5, _, v5 in _fields(v4):
                        out[key] = v5
                elif f4 == 2:                    # float_list (packed or not)
                    for f5, wt5, v5 in _fields(v4):
                        out[key] = float(np.frombuffer(v5, np.float32)[0]) if wt5 == 2 else struct.unpack("<f", v5)[0]
                elif f4 == 3:
                    for f5, wt5, v5 in _fields(v4):
                        out[key] = v5
    return out


def iter_records(path):
    with open(path, "rb") as fh:
        while True:
            head = fh.read(12)
            if len(head) < 12:
                return
            (ln,) = struct.unpack("<Q", head[:8])
            data = fh.read(ln)
            if len(data) < ln or len(fh.read(4)) < 4:  # truncated file (e.g. partial download)
                return
            yield _example(data)


# ---------------------------------------------------------------- calibration + covariance cache
def load_spec(dataset_dir):
    return json.load(open(os.path.join(dataset_dir, "spec.json")))


def load_offsets(dataset_dir, ident):
    return json.load(open(os.path.join(dataset_dir, "reftx-offsets-%s.json" % ident)))


def build_cache(dataset_dir, run, n_sub=128, max_points=None, progress=2000):
    """Parse one run, calibrate, and save per-datapoint 32x32 covariances (centre n_sub subcarriers)."""
    spec = load_spec(dataset_dir)
    ident = spec["identifier"]
    off = load_offsets(dataset_dir, ident)
    cpo, sto = np.asarray(off["cpo"]), np.asarray(off["sto"])
    out = os.path.join(dataset_dir, "%s_cov%d.npz" % (run, n_sub))
    Rs, tachy, lidar, times, snrs = [], [], [], [], []
    corr = None
    for k, rec in enumerate(iter_records(os.path.join(dataset_dir, run + ".tfrecords"))):
        csi = _tensor(rec["csi"])                       # (32, Nsub, 2) float32
        Nsub = csi.shape[1]
        csi = np.fft.fftshift(csi, axes=1)
        h = csi[..., 0].astype(np.complex64) + 1j * csi[..., 1]
        if corr is None:
            i = np.arange(Nsub)
            corr = np.exp(1j * (cpo[:, None] + 2 * np.pi * sto[:, None] * i[None, :] / Nsub)).astype(np.complex64)
            band = slice(Nsub // 2 - n_sub // 2, Nsub // 2 + n_sub // 2)
        h = (h * corr)[:, band]
        Rs.append((h @ h.conj().T / n_sub).astype(np.complex64))
        tachy.append(_tensor(rec["pos-tachy"]) if "pos-tachy" in rec else np.full(3, np.nan))
        lidar.append(_tensor(rec["pos-lidar"]) if "pos-lidar" in rec else np.full(2, np.nan))
        times.append(float(_tensor(rec["time"])) if isinstance(rec.get("time"), bytes) else rec.get("time", np.nan))
        snrs.append(_tensor(rec["snr"]) if "snr" in rec else np.full(32, np.nan))
        if progress and (k + 1) % progress == 0:
            print("  %d datapoints" % (k + 1), flush=True)
        if max_points and k + 1 >= max_points:
            break
    np.savez(out, R=np.array(Rs), tachy=np.array(tachy, float), lidar=np.array(lidar, float),
             time=np.array(times, float), snr=np.array(snrs, float), n_sub=n_sub,
             fc=spec["frequency"], bw=spec["bandwidth"], keys=np.array(sorted(rec.keys())))
    return out


def load_cache(dataset_dir, run, n_sub=128):
    return dict(np.load(os.path.join(dataset_dir, "%s_cov%d.npz" % (run, n_sub))))


# ---------------------------------------------------------------- geometry
def antenna_grid(spec):
    """assignments[row][col] = channel index (rows/cols as seen from FRONT of the array)."""
    return np.asarray(spec["antennas"][0]["assignments"])


def wavelength(spec):
    return C0 / spec["frequency"]

"""GMSK bursts (TS 45.002, 45.004): modulator and equalizing demodulator.

Differentially precoded GMSK (h = 0.5) turns by +-90 degrees per symbol.
After removing 90 degrees per symbol the signal is close to BPSK carrying
the *original* bits, smeared by the Gaussian pulse and the radio channel over
a few symbols. The demodulator estimates that response from the training
sequence and removes it with a 16-state max-log-MAP equalizer."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .params import SLOT, SPS

TSC = tuple(np.array([int(c) for c in s], np.uint8) for s in (
    "00100101110000100010010111", "00101101110111100010110111",
    "01000011101110100100001110", "01000111101101000100011110",
    "00011010111001000001101011", "01001110101100000100111010",
    "10100111110110001010011111", "11101111000100101110111100"))
SCH_TRAINING = np.array([int(c) for c in
                         "10111001011000100000010000001111"
                         "00101101010001010111011000011011"], np.uint8)
TSC_POS, SCH_POS = 61, 42           # first training bit in the burst
N_BITS = 148
N_TAPS = 5


@lru_cache(maxsize=4)
def _pulse(sps: int = SPS) -> np.ndarray:
    """Gaussian frequency pulse (BT = 0.3), 5 symbols, unit sum."""
    t = (np.arange(5 * sps) + 0.5) / sps - 2.5
    fine = np.linspace(-0.5, 0.5, 201)
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * 0.3)
    g = np.exp(-((t[:, None] - fine[None, :]) ** 2) / (2 * sigma ** 2)).sum(axis=1)
    return g / g.sum()


def modulate(bits) -> np.ndarray:
    """One time slot (SLOT samples) of the given bits; the guard period is
    filled with ones. Sample 4 i + 2 is the centre of bit i."""
    b = np.concatenate([np.ones(4, int), np.asarray(bits, int)])
    b = np.concatenate([b, np.ones(SLOT // SPS + 8 - len(b), int)])
    alpha = 1.0 - 2.0 * (b[1:] ^ b[:-1])                   # bit i -> alpha[i + 3]
    up = np.zeros(len(alpha) * SPS)
    up[::SPS] = alpha
    f = np.convolve(up, _pulse())
    phase = 0.5 * np.pi * np.cumsum(f)
    # the phase step of symbol i is centred 2.5 symbols after its impulse
    # and the symbol value is reached half a symbol later
    start = (3 + 2) * SPS + SPS // 2
    return np.exp(1j * phase[start:start + SLOT])


def normal_burst(data, tsc: int) -> np.ndarray:
    """148 bits from 114 data bits (stealing flags 1: control block)."""
    d, z = np.asarray(data, np.uint8), np.zeros(3, np.uint8)
    return np.concatenate([z, d[:57], [1], TSC[tsc], [1], d[57:], z]).astype(np.uint8)


def sch_burst(data) -> np.ndarray:
    d, z = np.asarray(data, np.uint8), np.zeros(3, np.uint8)
    return np.concatenate([z, d[:39], SCH_TRAINING, d[39:], z])


@lru_cache(maxsize=16)
def _ls(which: int):
    """(design matrix, pseudo-inverse) of a training sequence (8 = SCH)."""
    a = 1.0 - 2.0 * (SCH_TRAINING if which == 8 else TSC[which])
    m = np.array([[a[n - l] for l in range(N_TAPS)] for n in range(N_TAPS - 1, len(a))])
    return m, np.linalg.pinv(m)


def symbols(y: np.ndarray, starts) -> np.ndarray:
    """(bursts, 148) symbol-spaced samples, 90 degrees per symbol removed."""
    n = np.arange(N_BITS)
    idx = np.asarray(starts, np.int64)[:, None] + SPS * n
    return y[idx] * (-1j) ** (n % 4)


def estimate(r: np.ndarray, which: int):
    """Least-squares channel (bursts, taps) and noise variance per burst."""
    pos = SCH_POS if which == 8 else TSC_POS
    m, inv = _ls(which)
    seg = r[:, pos + N_TAPS - 1:pos + N_TAPS - 1 + len(m)]
    h = seg @ inv.T
    res = seg - h @ m.T
    nv = np.sum(np.abs(res) ** 2, axis=1) / (len(m) - N_TAPS)
    return h, nv


# state = a(n-1) .. a(n-4) as bits, MSB newest; bit 0 = +1
_ST = 1 << (N_TAPS - 1)
_NEXT = np.array([[(u << (N_TAPS - 2)) | (s >> 1) for u in range(2)] for s in range(_ST)])
_SYM = np.array([[[1 - 2 * u] + [1 - 2 * ((s >> (N_TAPS - 2 - k)) & 1)
                                 for k in range(N_TAPS - 1)]
                  for u in range(2)] for s in range(_ST)], float)
_PREV = np.array([[((s & (_ST // 2 - 1)) << 1) | b for b in range(2)] for s in range(_ST)])


def equalize(r: np.ndarray, h: np.ndarray, nv: np.ndarray) -> np.ndarray:
    """(bursts, 148) soft bits, max-log-MAP over all the bursts at once.
    The three tail bits at both ends are known zeros."""
    nb = len(r)
    ref = np.einsum("bl,sul->bsu", h, _SYM)
    nv = np.maximum(nv, 1e-3 * np.sum(np.abs(h) ** 2, axis=1) + 1e-20)
    g = -(np.abs(r[:, :, None, None] - ref[:, None]) ** 2) / nv[:, None, None, None]
    g[:, N_BITS - 3:, :, 1] = -1e9
    first = 3
    alpha = np.full((N_BITS + 1, nb, _ST), -1e9)
    alpha[first][:, :2] = 0.0                              # a0..a2 = +1, a(-1) unknown
    rows = np.arange(_ST)
    u_in = rows >> (N_TAPS - 2)
    for n in range(first, N_BITS):
        c = alpha[n][:, _PREV] + g[:, n][:, _PREV, u_in[:, None]]
        alpha[n + 1] = c.max(axis=2)
        alpha[n + 1] -= alpha[n + 1].max(axis=1, keepdims=True)
    beta = np.zeros((nb, _ST))
    out = np.full((nb, N_BITS), 50.0)
    for n in range(N_BITS - 1, first - 1, -1):
        b = g[:, n] + beta[:, _NEXT]
        t = alpha[n][:, :, None] + b
        out[:, n] = t[..., 0].max(axis=1) - t[..., 1].max(axis=1)
        beta = b.max(axis=2)
        beta -= beta.max(axis=1, keepdims=True)
    return np.clip(out, -50, 50)

"""GSM channel coding (TS 45.003): SCH and the 4-burst control block (BCCH/CCCH).

Soft values follow ltescan.coding: positive means bit 0."""
from __future__ import annotations

import numpy as np

from ..coding import bits_to_int, crc, int_to_bits

FIRE = (0x0004820009, 40)           # (D^23 + 1)(D^17 + D^3 + 1)
SCH_CRC = (0x175, 10)               # D^10 + D^8 + D^6 + D^5 + D^4 + D^2 + 1

# rate 1/2, K = 5: G0 = 1 + D^3 + D^4, G1 = 1 + D + D^3 + D^4.
# state = u(k-1) << 3 | ... | u(k-4); register = u << 4 | state
_G = (0b10011, 0b11011)
_PRED = np.array([[((s & 7) << 1) | b for b in range(2)] for s in range(16)])
_OUT = np.array([[[1.0 - 2 * (bin((((s >> 3) << 4) | _PRED[s, b]) & g).count("1") & 1)
                   for g in _G] for b in range(2)] for s in range(16)])


def conv_encode(u) -> np.ndarray:
    u = np.concatenate([np.zeros(4, int), np.asarray(u, int)])
    out = np.empty(2 * (len(u) - 4), np.uint8)
    out[0::2] = (u[4:] + u[1:-3] + u[:-4]) & 1
    out[1::2] = (u[4:] + u[3:-1] + u[1:-3] + u[:-4]) & 1
    return out


def viterbi(llr: np.ndarray) -> np.ndarray:
    """(blocks, 2 N) soft values -> (blocks, N) bits; the encoder starts and
    ends in state 0. The recursion runs over all the blocks at once."""
    nb, n = llr.shape[0], llr.shape[1] // 2
    m = np.full((nb, 16), -1e9)
    m[:, 0] = 0.0
    dec = np.empty((n, nb, 16), np.uint8)
    for t in range(n):
        bm = (llr[:, 2 * t, None, None] * _OUT[..., 0]
              + llr[:, 2 * t + 1, None, None] * _OUT[..., 1])
        c = m[:, _PRED] + bm
        dec[t] = c[..., 1] > c[..., 0]
        m = c.max(axis=2)
    s = np.zeros(nb, int)
    out = np.empty((nb, n), np.uint8)
    rows = np.arange(nb)
    for t in range(n - 1, -1, -1):
        out[:, t] = s >> 3
        s = _PRED[s, dec[t, rows, s]]
    return out


def _protect(d, spec) -> np.ndarray:
    """Data, inverted parity and 4 tail bits."""
    p = crc(d, spec) ^ ((1 << spec[1]) - 1)
    return np.concatenate([np.asarray(d, np.uint8), int_to_bits(p, spec[1]),
                           np.zeros(4, np.uint8)])


def _parity_ok(u, k, spec) -> bool:
    return bits_to_int(u[k:k + spec[1]]) == crc(u[:k], spec) ^ ((1 << spec[1]) - 1)


# ------------------------------------------------------------------- SCH
def sch_encode(bsic: int, fn: int) -> np.ndarray:
    """78 coded bits of the SCH burst (TS 44.018 9.1.30a for the fields)."""
    t1, t2, t3p = fn // 1326, fn % 26, (fn % 51 - 1) // 10
    v = (bsic << 19) | (t1 << 8) | (t2 << 3) | t3p         # 25 bits, MSB first
    msb = int_to_bits(v, 25)
    d = np.concatenate([msb[0:8][::-1], msb[8:16][::-1], msb[16:24][::-1], msb[24:]])
    return conv_encode(_protect(d, SCH_CRC))


def sch_decode(llr: np.ndarray) -> list[tuple[int, int] | None]:
    """(bursts, 78) soft values -> (BSIC, frame number), None = bad parity."""
    out = []
    for u in viterbi(llr):
        if not _parity_ok(u, 25, SCH_CRC):
            out.append(None)
            continue
        v = bits_to_int(np.concatenate([u[0:8][::-1], u[8:16][::-1], u[16:24][::-1], u[24:25]]))
        t1, t2, t3p = (v >> 8) & 0x7FF, (v >> 3) & 31, v & 7
        if t2 > 25 or t3p > 4:
            out.append(None)
            continue
        t3 = 10 * t3p + 1
        out.append((v >> 19, 51 * ((t3 - t2) % 26) + t3 + 1326 * t1))
    return out


# ------------------------------------------- 184-bit control block (xCCH)
_K = np.arange(456)
_BURST = _K % 4
_POS = 2 * ((49 * _K) % 57) + (_K % 8) // 4


def xcch_encode(data: bytes) -> np.ndarray:
    """23 octets -> (4, 114) bits of four normal bursts."""
    d = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    e = np.empty((4, 114), np.uint8)
    e[_BURST, _POS] = conv_encode(_protect(d, FIRE))
    return e


def xcch_decode(llr: np.ndarray) -> list[bytes | None]:
    """(blocks, 4, 114) soft values -> 23 octets each, None = bad parity."""
    return [np.packbits(u[:184], bitorder="little").tobytes() if _parity_ok(u, 184, FIRE)
            else None for u in viterbi(llr[:, _BURST, _POS])]

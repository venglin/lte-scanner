"""GSM cell search in a wideband capture.

1. One FFT of the whole capture; every ARFCN is cut out of it at 4 samples
   per symbol (Channelizer).
2. BCCH carriers are found by the FCCH, a pure tone of one burst 67.7 kHz
   above the carrier. The lag product of the samples is folded over the
   51-frame control multiframe and over its five FCCHs, so every FCCH of the
   capture adds up before anything is decided.
3. The SCH, one frame after each FCCH, gives the timing, the channel, the BSIC
   and the frame number.
4. The BCCH blocks (frames 2-5) are equalized, decoded and parsed. Repetitions
   of a System Information message that failed alone are combined.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
import os

import numpy as np
from scipy import fft as sfft

from . import coding, modem
from .params import (BANDS, FCCH_FRAMES, FRAME, FS, HYPERFRAME, MULTIFRAME, SLOT, SPACING, SPS,
                     SYMBOL_RATE, arfcn_band, arfcn_to_freq)
from .si import SystemInfo, si_type

TONE = SYMBOL_RATE / 4                # FCCH offset from the carrier
MIN_DURATION = 0.06                   # one FCCH and its SCH are inside for certain
USABLE = 0.8                          # share of the sample rate that is searched


class Channelizer:
    """Cuts narrow channels out of a capture through one long FFT."""

    def __init__(self, x: np.ndarray, fs: float, fc: float):
        fr = Fraction(FS / fs).limit_denominator(20000)
        k = len(x) // fr.denominator
        while k > 1 and sfft.next_fast_len(k) != k:
            k -= 1
        if k < 1:
            raise ValueError("capture too short")
        self.n, self.m = k * fr.denominator, k * fr.numerator
        self.fs, self.fc = fs, fc
        self.spec = sfft.fft(np.asarray(x[:self.n], np.complex64), workers=-1)
        # the receiver's DC offset is a tone like the FCCH
        d = max(1, int(300 * self.n / fs))
        self.spec[:d + 1] = 0
        self.spec[-d:] = 0

    def cut(self, f: float, flat: float = 90e3, stop: float = 130e3) -> np.ndarray:
        """Channel centred on f [Hz] at FS, passband +-flat, zero above +-stop."""
        c = int(round((f - self.fc) * self.n / self.fs))
        h = min(int(stop * self.n / self.fs), self.m // 2 - 1)
        k = np.arange(-h, h + 1)
        a = np.abs(k) * self.fs / self.n
        w = np.where(a <= flat, 1.0, 0.5 + 0.5 * np.cos(np.pi * (a - flat) / (stop - flat)))
        s = np.zeros(self.m, np.complex64)
        s[k] = self.spec[(c + k) % self.n] * w.astype(np.float32)
        return sfft.ifft(s, overwrite_x=True) * (self.m / self.n)


@dataclass
class Fcch:
    start: float                      # sample (at FS) of an FCCH of frame 0 mod 51 (or of a
    metric: float                     # shift of it by whole FCCH periods)
    cfo: float


_LAG = 4                              # two symbols at the 2 samples/symbol used here
_WIN = 284                            # 142 symbols


def find_fcch(y: np.ndarray, cfo_max: float, max_cells: int = 2) -> list[Fcch]:
    """FCCH patterns of the cells on one channel (y at FS)."""
    y = y[::2]
    period, frame = MULTIFRAME * FRAME // 2, FRAME // 2
    p = y[_LAG:] * np.conj(y[:-_LAG])
    e = 0.5 * (np.abs(y[_LAG:]) ** 2 + np.abs(y[:-_LAG]) ** 2)
    n_mf = -(-len(p) // period)

    def fold(v):
        v = np.concatenate([v, np.zeros(n_mf * period - len(v), v.dtype)])
        s = v.reshape(n_mf, period).sum(axis=0, dtype=np.complex128)
        s = sum(np.roll(s, -k * frame) for k in FCCH_FRAMES)
        c = np.cumsum(np.concatenate([[0], s, s[:_WIN]]))
        return c[_WIN:-1] - c[:period]

    pw, ew = fold(p), fold(e).real
    ok = ew > 0.2 * ew.max()
    m = np.where(ok, np.abs(pw) / np.maximum(ew, 1e-30), 0.0)
    floor = np.median(m[ok])
    n_fcch = max(1.0, len(p) / period * 5)
    thr = max(0.12, 6.0 / np.sqrt(n_fcch * 85))
    lag_s = 2 * _LAG / FS
    cfo = (np.angle(-pw)) / (2 * np.pi * lag_s)
    m = np.where(np.abs(cfo) <= cfo_max, m, 0.0)
    out = []
    for _ in range(max_cells):
        i = int(np.argmax(m))
        if m[i] - floor < thr:
            break
        # the metric has a flat top: its centre is the best timing
        near = np.arange(i - 60, i + 61) % period
        w = np.maximum(m[near] - 0.7 * m[i], 0)
        i0 = i + float(np.sum(w * np.arange(-60, 61)) / np.sum(w))
        out.append(Fcch(2 * (i0 - 4), float(m[i]), float(cfo[i])))
        k = (np.arange(period) - i) % frame                  # everything in this time slot
        m = np.where((k < 2 * _WIN) | (k > frame - 2 * _WIN), 0.0, m)
    return out


def _fine_cfo(y: np.ndarray, starts: np.ndarray) -> float:
    """Residual frequency error from the FCCH bursts at `starts` (samples)."""
    n, nfft = 140 * SPS, 16384
    starts = starts[(starts >= 0) & (starts + n + 16 <= len(y))]
    if not len(starts):
        return 0.0
    seg = y[starts[:, None] + 16 + np.arange(n)] * np.hanning(n)
    s = np.sum(np.abs(np.fft.fft(seg, nfft, axis=1)) ** 2, axis=0)
    f = np.fft.fftfreq(nfft, 1 / FS)
    s = np.where(np.abs(f - TONE) < 6e3, s, 0)
    i = int(np.argmax(s))
    a, b, c = s[i - 1], s[i], s[(i + 1) % nfft]
    d = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0
    return float(f[i] + d * FS / nfft - TONE)


@dataclass
class GsmBlock:
    """One decoded BCCH block."""
    fn: int                           # frame number of its first burst
    data: bytes                       # 23 octets
    t: float                          # time in the capture [s]
    combined: int = 1

    @property
    def name(self) -> str:
        return si_type(self.data) or f"RR 0x{self.data[2]:02x}"


@dataclass
class GsmCell:
    arfcn: int
    f_ref: float
    bsic: int
    fn: int                           # frame number of the first decoded SCH
    cfo: float
    rx_dbfs: float                    # power of the BCCH carrier
    snr_db: float                     # carrier to noise + interference, SCH training
    fcch_metric: float
    n_sch: int                        # SCH bursts decoded and consistent ...
    n_sch_seen: int                   # ... of this many in the capture
    blocks: list[GsmBlock] = field(default_factory=list)
    n_blocks_seen: int = 0
    info: SystemInfo = field(default_factory=SystemInfo)
    t_frame0: float = 0.0             # time of frame number 0 (mod hyperframe) [s]

    @property
    def ncc(self) -> int:
        return self.bsic >> 3

    @property
    def bcc(self) -> int:
        return self.bsic & 7

    @property
    def band(self) -> str:
        return arfcn_band(self.arfcn)

    @property
    def ppm(self) -> float:
        """Receiver clock error."""
        return -self.cfo / self.f_ref * 1e6

    @property
    def confirmed(self) -> bool:
        """The 10-bit SCH parity alone passes by chance now and then."""
        return self.n_sch >= 2 or bool(self.blocks)

    @property
    def si_names(self) -> list[str]:
        return sorted({b.name for b in self.blocks})


_TRAIN = modem.modulate(modem.sch_burst(np.zeros(78, np.uint8)))[
    (modem.SCH_POS + 2) * SPS:(modem.SCH_POS + 62) * SPS]


def _sch_timing(y, pred, reach=72):
    """Correlation with the SCH training sequence around the predicted burst
    starts: (offsets of the peaks, normalized peaks)."""
    n, pos = len(_TRAIN), (modem.SCH_POS + 2) * SPS
    off, val = np.zeros(len(pred)), np.zeros(len(pred))
    for i, s in enumerate(pred):
        seg = y[s + pos - reach:s + pos + n + reach]
        c = np.abs(np.correlate(seg, _TRAIN, "valid"))
        cs = np.cumsum(np.concatenate([[0], np.abs(seg) ** 2]))
        q = c / np.sqrt(np.maximum(cs[n:] - cs[:-n], 1e-30) * n)
        k = int(np.argmax(q))
        off[i], val[i] = k - reach, q[k]
    return off, val


def _decode_cell(y: np.ndarray, arfcn: int, det: Fcch, cfo: float) -> GsmCell | None:
    """SCH and BCCH of the cell whose FCCHs `det` describes; y has the
    frequency error `cfo` already removed."""
    f_ref = arfcn_to_freq(arfcn)
    # sample clock and LO share one oscillator: frames are longer or shorter
    stretch = 1 - cfo / f_ref
    margin = 100
    mid = len(y) / 2
    n_mf = int(len(y) // (MULTIFRAME * FRAME)) + 2
    idx = np.array([MULTIFRAME * m + k + 1 for m in range(-1, n_mf) for k in FCCH_FRAMES])

    def place(i, base):
        t = base + np.asarray(i) * FRAME
        return mid + (t - mid) * stretch

    s = np.round(place(idx, det.start)).astype(int)
    keep = (s >= margin) & (s + SLOT + margin <= len(y))
    idx, s = idx[keep], s[keep]
    if not len(s):
        return None
    off, val = _sch_timing(y, s)
    good = val > max(0.4, 0.6 * val.max())
    if not good.any():
        return None
    med = np.median(off[good])
    good &= np.abs(off - med) <= 12
    if not good.any():
        return None
    if good.sum() >= 4:
        a, b = np.polyfit(idx[good], off[good], 1)
    else:
        a, b = 0.0, float(np.mean(off[good]))

    def starts(i):
        return np.round(place(i, det.start) + a * np.asarray(i) + b).astype(int)

    # the channel window that leaves the smallest residual on the training
    s = starts(idx)
    ok = (s >= 20) & (s + SLOT + 20 <= len(y))
    idx, s = idx[ok], s[ok]
    if not len(s):
        return None
    best = None
    for p in range(-14, 7):
        r = modem.symbols(y, s + p)
        h, nv = modem.estimate(r, 8)
        q = np.sum(nv) / np.sum(np.abs(h) ** 2)
        if best is None or q < best[0]:
            best = (q, p, r, h, nv)
    _, p, r, h, nv = best
    soft = modem.equalize(r, h, nv)
    dec = coding.sch_decode(np.concatenate(
        [soft[:, 3:42], soft[:, 106:145]], axis=1))
    votes = {}
    for i, d in zip(idx, dec):
        if d is not None:
            votes.setdefault((d[0], (d[1] - int(i)) % HYPERFRAME), []).append(int(i))
    if not votes:
        return None
    (bsic, fn0), hits = max(votes.items(), key=lambda v: len(v[1]))
    used = np.isin(idx, hits)
    sig = np.sum(np.abs(h[used]) ** 2, axis=1).mean()
    burst = np.arange(16, 146 * SPS)
    power = np.mean(np.abs(y[s[used][:, None] + p + burst]) ** 2)
    cell = GsmCell(arfcn, f_ref, bsic, (fn0 + hits[0]) % HYPERFRAME, cfo,
                   10 * np.log10(power + 1e-20),
                   10 * np.log10(sig / max(nv[used].mean(), 1e-3 * sig)),
                   det.metric, len(hits), len(idx))
    cell.t_frame0 = (float(place(0, det.start)) + b + p) / FS - fn0 * FRAME / FS

    # BCCH: frames 2-5 of every multiframe
    lo, hi = (int(v // FRAME) for v in (-det.start, len(y) - det.start))
    first = [i for i in range(lo - 1, hi + 1) if (fn0 + i) % MULTIFRAME == 2]
    bl = np.array([[i + k for k in range(4)] for i in first], int).reshape(-1, 4)
    if len(bl):
        s = starts(bl) + p
        ok = (s[:, 0] >= 0) & (s[:, 3] + SLOT <= len(y))
        bl, s = bl[ok], s[ok]
    if not len(bl):
        return cell
    r = modem.symbols(y, s.reshape(-1))
    h, nv = modem.estimate(r, cell.bcc)
    soft = modem.equalize(r, h, nv)
    llr = np.concatenate([soft[:, 3:60], soft[:, 88:145]], axis=1).reshape(-1, 4, 114)
    cell.n_blocks_seen = len(bl)
    data = coding.xcch_decode(llr)
    fns = [(fn0 + int(b[0])) % HYPERFRAME for b in bl]
    for f, d, t in zip(fns, data, s[:, 0]):
        if d is not None and d[1] & 15 == 6:
            cell.blocks.append(GsmBlock(f, d, t / FS))
    # the message type follows from TC = FN div 51 mod 8 (TS 45.002 6.3.1.3);
    # SI3 and SI4 come twice per cycle of 8 multiframes
    have = {(b.fn // 51) % 8 for b in cell.blocks}
    groups = {}
    for i, f in enumerate(fns):
        tc = (f // 51) % 8
        g = {6: 2, 7: 3}.get(tc, tc)
        if data[i] is None and not have & ({g, g + 4} if g in (2, 3) else {g}):
            groups.setdefault(g, []).append(i)
    for g in groups.values():
        if len(g) > 1:
            d = coding.xcch_decode(llr[g].sum(axis=0)[None])[0]
            if d is not None and d[1] & 15 == 6:
                cell.blocks.append(GsmBlock(fns[g[-1]], d, s[g[-1], 0] / FS, len(g)))
    cell.blocks.sort(key=lambda b: b.t)
    for b in cell.blocks:
        cell.info.add(b.data)
    return cell


def search_arfcn(ch: Channelizer, arfcn: int, cfo_max: float) -> list[GsmCell]:
    f = arfcn_to_freq(arfcn)
    out = []
    for det in find_fcch(ch.cut(f, 120e3, 170e3), cfo_max):
        y = ch.cut(f + det.cfo)
        n_mf = len(y) // (MULTIFRAME * FRAME) + 1
        st = np.array([det.start + (MULTIFRAME * m + k) * FRAME
                       for m in range(n_mf) for k in FCCH_FRAMES])
        cfo = det.cfo + _fine_cfo(y, np.round(st).astype(int))
        c = _decode_cell(ch.cut(f + cfo), arfcn, det, cfo)
        if c is not None and all(o.bsic != c.bsic or o.fn != c.fn for o in out):
            out.append(c)
    return out


def gsm_search(x: np.ndarray, fs: float, fc: float, arfcns=None,
               cfo_max: float | None = None) -> list[GsmCell]:
    """All the GSM cells in a capture centred on fc. arfcns: only these
    (default: every ARFCN inside the usable part of the capture)."""
    if len(x) < MIN_DURATION * fs:
        raise RuntimeError(f"a GSM search needs at least {MIN_DURATION * 1e3:.0f} ms of signal "
                           "(2 s for all the System Information messages)")
    reach = 0.5 * fs - 170e3
    if arfcns is None:
        reach = USABLE / 2 * fs
        arfcns = [n for b in BANDS.values() for n in b]
    todo = [n for n in arfcns if abs(arfcn_to_freq(n) - fc) <= reach]
    if not todo:
        return []
    ch = Channelizer(x, fs, fc)

    def one(n):
        return search_arfcn(ch, n, cfo_max or 20e-6 * arfcn_to_freq(n))

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        return [c for r in ex.map(one, todo) for c in r]


def plan_captures(arfcns, fs: float) -> list[tuple[float, list[int]]]:
    """(centre frequency, ARFCNs) of the captures that cover `arfcns`. The
    centre lies between two carriers, away from the receiver's DC offset."""
    todo = sorted(set(arfcns), key=arfcn_to_freq)
    out = []
    if len(todo) == 1:
        return [(arfcn_to_freq(todo[0]) + min(0.7e6, 0.25 * fs), todo)]
    while todo:
        f0 = arfcn_to_freq(todo[0])
        grp = [n for n in todo if arfcn_to_freq(n) - f0 <= USABLE * fs]
        mid = (f0 + arfcn_to_freq(grp[-1])) / 2
        out.append((SPACING * np.floor(mid / SPACING) + SPACING / 2, grp))
        todo = todo[len(grp):]
    return out

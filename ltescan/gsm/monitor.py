"""Continuous reception of one cell's BCCH and CCCH (time slot 0).

The tracker is fed with a sample stream in pieces of any length. The cell is
acquired with the search of search.py; after that every piece is aligned by
its SCHs and tone bursts, so clock drift is followed, and each control block
is decoded once, no matter where the pieces were cut."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import coding, modem
from .ccch import CcchInfo, sanitize
from .params import FRAME, FS, HYPERFRAME, MULTIFRAME, SLOT, arfcn_to_freq
from .search import Channelizer, GsmCell, _fine_cfo, _sch_timing, search_arfcn
from .si import SystemInfo, si_type

ACQUIRE = 0.5                         # signal needed for the acquisition [s]
STEP = 0.24                           # process at least a multiframe at a time [s]
# first frames (mod 51) of the CCCH blocks in time slot 0. The combined
# channel has only three; the frames after them are dedicated channels (SDCCH/4)
CCCH_COMBINED = (6, 12, 16)
CCCH_FULL = (6, 12, 16, 22, 26, 32, 36, 42, 46)


@dataclass
class Block:
    fn: int
    t: float                          # time in the stream [s]
    channel: str                      # "BCCH" or "CCCH"
    data: bytes                       # identities already removed
    info: CcchInfo


@dataclass
class Stats:
    """Counters of one reporting interval."""
    blocks: dict = field(default_factory=lambda: {"BCCH": [0, 0], "CCCH": [0, 0]})
    messages: dict = field(default_factory=dict)
    tmsi: int = 0
    imsi: int = 0
    cs: int = 0
    ps: int = 0
    ta: list = field(default_factory=list)
    snr: list = field(default_factory=list)
    level: list = field(default_factory=list)
    lost: int = 0                     # times the cell had to be acquired again

    def add(self, b: Block):
        i = b.info
        self.messages[i.kind] = self.messages.get(i.kind, 0) + 1
        self.tmsi += i.tmsi
        self.imsi += i.imsi
        self.cs += i.cs
        self.ps += i.ps
        self.ta += i.ta

    @property
    def ccch_load(self) -> float | None:
        """Share of the decoded CCCH blocks that carry anything."""
        n = self.blocks["CCCH"][0]
        return 1 - self.messages.get("idle", 0) / n if n else None


class Tracker:
    def __init__(self, arfcn: int, fs: float, fc: float, cfo_max: float | None = None,
                 bsic: int | None = None):
        self.arfcn, self.fs, self.fc = arfcn, fs, fc
        self.f_ref = arfcn_to_freq(arfcn)
        self.cfo_max = cfo_max or 20e-6 * self.f_ref
        self.bsic = bsic
        self.cell: GsmCell | None = None
        self.info = SystemInfo()
        self.stats = Stats()
        self.buf = np.zeros(0, np.complex64)
        self.n0 = 0                   # stream index of buf[0]
        self.misses = 0
        self.done = -1                # frame count of the last block handled

    # -- stream
    def gap(self):
        """The stream was interrupted: samples are missing after this point."""
        self.n0 += len(self.buf)
        self.buf = self.buf[:0]
        self._drop()

    def _drop(self):
        if self.cell is not None:
            self.stats.lost += 1
        self.cell, self.misses, self.done = None, 0, -1

    def feed(self, x: np.ndarray) -> list[Block]:
        self.buf = np.concatenate([self.buf, x])
        out = []
        if self.cell is None:
            if len(self.buf) < ACQUIRE * self.fs:
                return out
            self._acquire()
            if self.cell is None:
                self._trim(len(self.buf) - int(0.3 * self.fs))
                return out
        if len(self.buf) >= STEP * self.fs:
            out = self._process()
        return out

    def _trim(self, n: int):
        n = max(0, min(n, len(self.buf)))
        self.buf = self.buf[n:].copy()
        self.n0 += n

    def _acquire(self):
        found = search_arfcn(Channelizer(self.buf, self.fs, self.fc), self.arfcn, self.cfo_max)
        found = [c for c in found if c.confirmed and self.bsic in (None, c.bsic)]
        if not found:
            return
        c = max(found, key=lambda c: c.snr_db)
        self.bsic = c.bsic                           # stay with this cell from now on
        self.cell = c
        self.cfo = c.cfo
        # frame count k (not wrapped) starts at time t_ref + (k - k_ref) frames
        self.k_ref = c.fn
        self.frame_s = FRAME / FS * (1 - c.cfo / self.f_ref)
        # t_frame0 extrapolates over the whole frame number at the nominal rate
        self.t_ref = self.n0 / self.fs + c.t_frame0 + self._unwrap(c) * FRAME / FS

    @staticmethod
    def _unwrap(c: GsmCell) -> int:
        """The frame number of c as t_frame0 counts it (without wrapping)."""
        n = round(-c.t_frame0 * FS / FRAME)
        return c.fn + HYPERFRAME * round((n - c.fn) / HYPERFRAME)

    def _t(self, k):
        return self.t_ref + (np.asarray(k) - self.k_ref) * self.frame_s

    # -- decoding
    def _blocks_at(self) -> dict[int, str]:
        full = self.info.ccch_conf is not None and self.info.ccch_conf != 1
        return {2: "BCCH", **{t: "CCCH" for t in (CCCH_FULL if full else CCCH_COMBINED)}}

    def _process(self) -> list[Block]:
        ch = Channelizer(self.buf, self.fs, self.fc)
        y = ch.cut(self.f_ref + self.cfo)
        t0 = self.n0 / self.fs
        dur = len(y) / FS

        def sample(k):
            return np.round((self._t(k) - t0) * FS).astype(int)

        # every frame that lies completely inside
        lo = self.k_ref + int(np.ceil((t0 - self.t_ref) / self.frame_s + 0.03))
        hi = self.k_ref + int(np.floor((t0 + dur - self.t_ref) / self.frame_s - 0.16))
        frames = np.arange(lo, hi + 1)
        t3 = frames % MULTIFRAME
        sch = frames[(t3 % 10 == 1) & (t3 < 50)]
        good, p = self._align(y, sch, sample(sch))
        if not good:
            self.misses += 1
            if self.misses >= 4:
                self._drop()
                self._trim(len(self.buf) - int(0.05 * self.fs))
                return []
        else:
            self.misses = 0
            fcch = frames[(t3 % 10 == 0) & (t3 < 50)]
            df = _fine_cfo(y, sample(fcch))
            if abs(df) < 400:
                self.cfo += 0.3 * df
                self.frame_s = FRAME / FS * (1 - self.cfo / self.f_ref)

        kinds = self._blocks_at()
        ks = [int(k) for k in frames
              if k % MULTIFRAME in kinds and k > self.done and k + 3 <= hi]
        out = []
        if ks:
            s = sample(np.array(ks)[:, None] + np.arange(4)) + p
            r = modem.symbols(y, s.reshape(-1))
            h, nv = modem.estimate(r, self.cell.bcc)
            soft = modem.equalize(r, h, nv)
            llr = np.concatenate([soft[:, 3:60], soft[:, 88:145]], axis=1).reshape(-1, 4, 114)
            for k, d in zip(ks, coding.xcch_decode(llr)):
                chan = kinds[k % MULTIFRAME]
                self.stats.blocks[chan][1] += 1
                if d is None:
                    continue
                self.stats.blocks[chan][0] += 1
                d, info = sanitize(d)
                if chan == "BCCH" and si_type(d):
                    self.info.add(d)
                b = Block(k % HYPERFRAME, float(self._t(k)), chan, d, info)
                self.stats.add(b)
                out.append(b)
            self.done = ks[-1]
        # keep everything from the first block that is not complete yet
        nxt = next(k for k in range(max(self.done + 1, lo), hi + 60) if k % MULTIFRAME in kinds)
        keep = min(self._t(nxt), self._t(hi)) - 2e-3
        self._trim(int((keep - t0) * self.fs))
        # no loss of precision after days: move the reference along
        self.t_ref, self.k_ref = float(self._t(hi)), hi
        return out

    def _align(self, y, sch, s) -> tuple[bool, int]:
        """Timing correction from the SCHs; (cell seen, channel window)."""
        p = getattr(self, "window", -4)
        ok = (s >= 100) & (s + SLOT + 100 <= len(y))
        sch, s = sch[ok], s[ok]
        if not len(s):
            return True, p                           # nothing to judge by
        off, val = _sch_timing(y, s)
        best = val > max(0.4, 0.7 * val.max())
        if best.any():
            d = float(np.median(off[best]))
            self.t_ref += (d if abs(d) > 8 else 0.5 * d) / FS
            s = np.round(s + d).astype(int)
        cand = []
        for q in range(-10, 3):
            r = modem.symbols(y, s + q)
            h, nv = modem.estimate(r, 8)
            cand.append((np.sum(nv) / np.sum(np.abs(h) ** 2), q, r, h, nv))
        _, q, r, h, nv = min(cand, key=lambda v: v[0])
        soft = modem.equalize(r, h, nv)
        dec = coding.sch_decode(np.concatenate([soft[:, 3:42], soft[:, 106:145]], axis=1))
        seen = sum(d == (self.cell.bsic, int(k) % HYPERFRAME) for d, k in zip(dec, sch))
        if seen:
            self.window = q
            sig = np.mean(np.sum(np.abs(h) ** 2, axis=1))
            self.stats.snr.append(10 * np.log10(sig / max(nv.mean(), 1e-3 * sig)))
            burst = y[s[:, None] + np.arange(16, 146 * 4)]
            self.stats.level.append(10 * np.log10(np.mean(np.abs(burst) ** 2) + 1e-20))
        return seen > 0, getattr(self, "window", -4)

"""System Information messages on the BCCH (TS 44.018 9.1.31 ff., 10.5.2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..coding import bits_to_int

SI_TYPES = {0x19: "SI1", 0x1A: "SI2", 0x02: "SI2bis", 0x03: "SI2ter", 0x07: "SI2quater",
            0x1B: "SI3", 0x1C: "SI4", 0x1D: "SI5", 0x1E: "SI6", 0x1F: "SI7", 0x18: "SI8",
            0x04: "SI9", 0x00: "SI13", 0x3D: "SI16", 0x3E: "SI17"}


def si_type(msg: bytes) -> str | None:
    """Name of a System Information message, None for anything else."""
    if len(msg) != 23 or msg[1] != 0x06:                   # RR management
        return None
    return SI_TYPES.get(msg[2])


def decode_lai(b: bytes) -> tuple[str, str, int]:
    """MCC, MNC (2 or 3 digits) and LAC."""
    mcc = f"{b[0] & 15:X}{b[0] >> 4:X}{b[1] & 15:X}"
    mnc = f"{b[2] & 15:X}{b[2] >> 4:X}" + ("" if b[1] >> 4 == 15 else f"{b[1] >> 4:X}")
    return mcc, mnc, (b[3] << 8) | b[4]


def encode_lai(mcc: str, mnc: str, lac: int) -> bytes:
    m3 = int(mnc[2]) if len(mnc) == 3 else 15
    return bytes([int(mcc[1]) << 4 | int(mcc[0]), m3 << 4 | int(mcc[2]),
                  int(mnc[1]) << 4 | int(mnc[0]), lac >> 8, lac & 255])


def decode_freq_list(b: bytes) -> list[int]:
    """ARFCNs of a 16-octet cell channel / neighbour cell description
    (10.5.2.1b): bit map 0, variable bit map or a range format (annex J)."""
    bits = np.unpackbits(np.frombuffer(b, np.uint8))
    if b[0] >> 6 == 0:                                      # bit map 0: ARFCN 124 .. 1
        return sorted(124 - int(i) for i in np.nonzero(bits[4:])[0])
    if b[0] >> 6 != 2:
        return []
    fmt = (b[0] >> 1) & 7
    if fmt < 4:
        rng, orig, pos = 1024, 0, 6
        out = {0} if b[0] & 4 else set()
    else:
        orig, pos = bits_to_int(bits[7:17]), 17
        out = {orig}
        if fmt == 7:
            return sorted(out | {(orig + 1 + int(i)) % 1024
                                 for i in np.nonzero(bits[pos:])[0]})
        rng = {4: 512, 5: 256, 6: 128}[fmt]
    w = [0]
    while True:                                              # W(1), W(2) ...
        n = rng.bit_length() - len(w).bit_length()           # one bit less per tree level
        if n < 1 or pos + n > len(bits):
            break
        v = bits_to_int(bits[pos:pos + n])
        if v == 0:
            break
        w.append(v)
        pos += n
    for k in range(1, len(w)):
        v, i = w[k], k
        while i > 1:                                         # up the binary tree
            top = 1 << (i.bit_length() - 1)
            mod = rng // (top // 2) - 1
            low = 2 * i < 3 * top
            i = i - top // 2 if low else i - top
            v = (w[i] - ((mod + 1) // 2 if low else 0) + v - 1) % mod + 1
        out.add((orig + v) % 1024)
    return sorted(out)


def encode_bitmap0(arfcns) -> bytes:
    v = sum(1 << (n - 1) for n in arfcns)
    return v.to_bytes(16, "big")


@dataclass
class SystemInfo:
    """What the decoded messages say about the cell."""
    mcc: str | None = None
    mnc: str | None = None
    lac: int | None = None
    ci: int | None = None
    cell_arfcns: list[int] | None = None                     # SI1
    neighbours: list[int] = field(default_factory=list)      # SI2, 2bis, 2ter
    barred: bool | None = None
    rxlev_access_min: int | None = None                      # dBm
    hysteresis_db: int | None = None
    ms_txpwr_max_cch: int | None = None
    ccch_conf: int | None = None
    bs_ag_blks_res: int | None = None
    bs_pa_mfrms: int | None = None
    t3212_h: float | None = None
    imsi_attach: bool | None = None

    @property
    def plmn(self) -> str | None:
        return f"{self.mcc}-{self.mnc}" if self.mcc else None

    def _selection(self, b: bytes):
        self.hysteresis_db = 2 * (b[0] >> 5)
        self.ms_txpwr_max_cch = b[0] & 31
        self.rxlev_access_min = -110 + (b[1] & 63)

    def add(self, m: bytes):
        t = si_type(m)
        rach = {"SI1": 19, "SI2": 20, "SI2bis": 19, "SI3": 16, "SI4": 10}.get(t)
        if rach is not None:
            self.barred = bool(m[rach] & 2)
        if t == "SI1":
            self.cell_arfcns = decode_freq_list(m[3:19])
        elif t in ("SI2", "SI2bis", "SI2ter"):
            self.neighbours = sorted(set(self.neighbours) | set(decode_freq_list(m[3:19])))
        elif t == "SI3":
            self.ci = (m[3] << 8) | m[4]
            self.mcc, self.mnc, self.lac = decode_lai(m[5:10])
            self.imsi_attach = bool(m[10] & 0x40)
            self.bs_ag_blks_res = (m[10] >> 3) & 7
            self.ccch_conf = m[10] & 7
            self.bs_pa_mfrms = (m[11] & 7) + 2
            self.t3212_h = m[12] / 10
            self._selection(m[14:16])
        elif t == "SI4":
            self.mcc, self.mnc, self.lac = decode_lai(m[3:8])
            self._selection(m[8:10])

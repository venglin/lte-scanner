"""BTS generator: the BCCH carrier (TS0: FCCH, SCH, BCCH, CCCH; the other time
slots carry random bursts) with System Information messages."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import coding, modem
from .params import MULTIFRAME, SLOT
from .si import encode_bitmap0, encode_lai

FILL = bytes([0x01, 0x03, 0x01]) + b"\x2b" * 20              # L2 fill frame


@dataclass
class BtsConfig:
    arfcn: int = 50
    bsic: int = 0o25
    fn0: int = 51 * 26 * 700 + 1234
    mcc: str = "001"
    mnc: str = "01"
    lac: int = 0x1234
    ci: int = 0xABCD
    neighbours: list[int] = field(default_factory=lambda: [12, 33, 77])
    barred: bool = False
    combined: bool = False                                   # CCCH-CONF 1
    ccch: list[bytes] = field(default_factory=list)          # messages, sent in turn
    seed: int = 0


def si_messages(c: BtsConfig) -> dict[int, bytes]:
    """23-octet messages by TC (TS 45.002 6.3.1.3)."""
    rach = bytes([0xB9 | (2 if c.barred else 0), 0, 0])
    lai = encode_lai(c.mcc, c.mnc, c.lac)
    sel = bytes([(3 << 5) | 5, 8])                            # 6 dB, power 5, -102 dBm
    own = encode_bitmap0([n for n in [c.arfcn] if 1 <= n <= 124])
    si1 = bytes([0x55, 6, 0x19]) + own + rach + b"\x2b"
    si2 = bytes([0x59, 6, 0x1A]) + encode_bitmap0(c.neighbours) + b"\xff" + rach
    si3 = (bytes([0x49, 6, 0x1B]) + c.ci.to_bytes(2, "big") + lai
           + bytes([0x40 | (2 << 3) | c.combined, 3, 20, 0x05]) + sel + rach + b"\x2b" * 4)
    si4 = bytes([0x31, 6, 0x1C]) + lai + sel + rach + b"\x2b" * 10
    return {0: si1, 1: si2, 2: si3, 3: si4, 4: si1, 5: si2, 6: si3, 7: si4}


def generate(c: BtsConfig, n_frames: int) -> np.ndarray:
    """n_frames TDMA frames from frame number fn0 at 4 samples per symbol."""
    rng = np.random.default_rng(c.seed)
    si = {tc: coding.xcch_encode(m) for tc, m in si_messages(c).items()}
    ccch = [coding.xcch_encode(m) for m in c.ccch or [FILL]]
    n_ccch = 0
    fcch = modem.modulate(np.zeros(148, np.uint8))
    bcc = c.bsic & 7
    out = np.empty((n_frames * 8, SLOT), np.complex64)
    for i in range(n_frames):
        fn = c.fn0 + i
        t3 = fn % MULTIFRAME
        if t3 % 10 == 0 and t3 < 50:
            b = fcch
        elif t3 % 10 == 1:
            b = modem.modulate(modem.sch_burst(coding.sch_encode(c.bsic, fn)))
        elif t3 == 50:
            b = modem.modulate(modem.normal_burst(rng.integers(0, 2, 114), bcc))
        else:
            k = t3 % 10 - 2                                   # two blocks between SCHs
            if k % 4 == 0 or i == 0:
                e = ccch[n_ccch % len(ccch)]
                n_ccch += t3 >= 6
            if t3 < 6:
                e = si[(fn // 51) % 8]
            elif c.combined and t3 >= 22:                     # SDCCH/4
                e = rng.integers(0, 2, (4, 114))
            b = modem.modulate(modem.normal_burst(e[k % 4], bcc))
        out[8 * i] = b
        for ts in range(1, 8):
            out[8 * i + ts] = modem.modulate(
                modem.normal_burst(rng.integers(0, 2, 114), bcc))
    return out.reshape(-1)

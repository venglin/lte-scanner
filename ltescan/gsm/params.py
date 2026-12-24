"""GSM numerology and channel raster (TS 45.002, TS 45.005)."""
from __future__ import annotations

SYMBOL_RATE = 1625e3 / 6            # 270.833 ksym/s
SPS = 4                             # samples per symbol of the receiver
FS = SPS * SYMBOL_RATE              # 1.08333 Msps
SLOT = 625                          # samples per time slot (156.25 symbols)
FRAME = 8 * SLOT                    # samples per TDMA frame (4.615 ms)
MULTIFRAME = 51                     # frames of the control multiframe (235.4 ms)
HYPERFRAME = 2048 * 26 * 51
SPACING = 200e3

FCCH_FRAMES = (0, 10, 20, 30, 40)   # frame number mod 51, time slot 0
SCH_FRAMES = (1, 11, 21, 31, 41)
BCCH_FRAMES = (2, 3, 4, 5)

# name: ARFCNs in frequency order
BANDS = {
    "850": tuple(range(128, 252)),
    "900": tuple(range(975, 1024)) + tuple(range(0, 125)),     # E-GSM
    "gsmr": tuple(range(955, 975)),                             # railways
    "1800": tuple(range(512, 886)),
}


def arfcn_to_freq(n: int) -> float:
    """Downlink carrier frequency [Hz]."""
    if 0 <= n <= 124:
        return 935e6 + SPACING * n
    if 955 <= n <= 1023:
        return 935e6 + SPACING * (n - 1024)
    if 512 <= n <= 885:
        return 1805.2e6 + SPACING * (n - 512)
    if 128 <= n <= 251:
        return 869.2e6 + SPACING * (n - 128)
    raise ValueError(f"ARFCN {n} is not in a supported GSM band ({', '.join(BANDS)})")


def arfcn_band(n: int) -> str:
    return next((b for b, a in BANDS.items() if n in a), "?")


def arfcns_between(f0: float, f1: float) -> list[int]:
    """ARFCNs whose carrier lies in f0..f1, in frequency order."""
    out = [n for a in BANDS.values() for n in a if f0 <= arfcn_to_freq(n) <= f1]
    return sorted(out, key=arfcn_to_freq)

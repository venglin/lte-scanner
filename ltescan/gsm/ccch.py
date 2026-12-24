"""Common control channel messages (TS 44.018 9.1.18 ff.): paging and
immediate assignments, with every subscriber identity removed.

Paging carries TMSIs and IMSIs, and the rest octets of an assignment may
carry a TLLI. sanitize() zeroes the identities (only their type stays) and
replaces the rest octets by padding *before* a block is counted, shown or
exported; whatever it does not recognize is zeroed as a whole."""
from __future__ import annotations

from dataclasses import dataclass

from .si import si_type

PAGING = {0x21: 1, 0x22: 2, 0x24: 3}
IMM_ASS, IMM_ASS_EXT, IMM_ASS_REJ = 0x3F, 0x39, 0x3A
PAD = 0x2B


@dataclass
class CcchInfo:
    kind: str                         # "PAG", "IA", "REJ", "SI", "idle", "other"
    tmsi: int = 0                     # paged identities by type
    imsi: int = 0
    other_id: int = 0
    cs: int = 0                       # assignments: SDCCH/TCH, packet (GPRS/EDGE)
    ps: int = 0
    ta: tuple[int, ...] = ()          # timing advances (554 m each)


def _mask_identity(m: bytearray, i: int, info: CcchInfo) -> int:
    """Mask the length-value coded mobile identity at i; returns its end."""
    n = m[i]
    end = i + 1 + n
    if n == 0 or end > len(m):
        m[i + 1:] = bytes(len(m) - i - 1)
        return len(m)
    t = m[i + 1] & 7
    if t == 4:
        info.tmsi += 1
    elif t == 1:
        info.imsi += 1
    elif t:
        info.other_id += 1
    # the high nibble of the first octet is a digit except for the TMSI
    m[i + 1] = m[i + 1] & 0x0F | (0xF0 if t in (0, 4) else 0)
    m[i + 2:end] = bytes(n - 1)
    return end


def sanitize(msg: bytes) -> tuple[bytes, CcchInfo]:
    """(message without subscriber identities, what it was)."""
    m = bytearray(msg)
    if si_type(msg):
        return msg, CcchInfo("SI")
    if m[1] & 15 != 6:                                       # L2 fill frames
        if msg[0] == 1 and set(msg[3:]) == {PAD}:            # 01 03 01 2b.. or 01 2b 2b..
            return msg, CcchInfo("idle")
        return bytes(23), CcchInfo("other")
    t = m[2]
    if t in PAGING:
        info = CcchInfo("PAG")
        if PAGING[t] == 1:
            end = _mask_identity(m, 4, info)
        elif PAGING[t] == 2:
            m[4:12] = bytes(8)
            info.tmsi, end = 2, 12
        else:
            m[4:20] = bytes(16)
            info.tmsi, end = 4, 20
        if PAGING[t] < 3 and end < 22 and m[end] == 0x17:
            end = _mask_identity(m, end + 1, info)
        m[end:] = bytes([PAD]) * (23 - end)
        if not (info.tmsi or info.imsi or info.other_id):
            info.kind = "idle"                               # a paging block without a page
        return bytes(m), info
    if t in (IMM_ASS, IMM_ASS_EXT, IMM_ASS_REJ):
        info = CcchInfo("REJ" if t == IMM_ASS_REJ else "IA")
        end = min(23, 1 + (m[0] >> 2))
        if t == IMM_ASS:
            end = min(end, 12 + m[11])                       # up to the mobile allocation
            if m[3] & 0x10:
                info.ps = 1
            else:
                info.cs = 1
            info.ta = (m[10] & 63,)
        elif t == IMM_ASS_EXT:
            info.cs, info.ta = 2, (m[10] & 63, m[17] & 63)
        else:
            end = min(end, 20)
        m[end:] = bytes([PAD]) * (23 - end)
        return bytes(m), info
    m[3:] = bytes(20)
    return bytes(m), CcchInfo("other")

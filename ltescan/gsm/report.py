"""Text and JSON reports of GSM cells."""
from __future__ import annotations

from .search import GsmCell


def _ranges(v: list[int]) -> str:
    return " ".join(str(n) for n in v) or "none"


def scan_table(cells: list[GsmCell]) -> str:
    L = [f"{'ARFCN':>5} {'MHz':>7} {'Band':>4} {'BSIC':>4} {'RX dBFS':>7} {'SNR dB':>6} "
         f"{'CFO Hz':>7}  PLMN / LAC / CI"]
    for c in cells:
        i = c.info
        ident = (f"{i.plmn} / {i.lac} / {i.ci if i.ci is not None else '-'}" if i.mcc else "-")
        L.append(f"{c.arfcn:>5} {c.f_ref / 1e6:>7.1f} {c.band:>4} {c.ncc}{c.bcc:<3} "
                 f"{c.rx_dbfs:>7.1f} {c.snr_db:>6.1f} {c.cfo:>+7.0f}  {ident}")
    return "\n".join(L)


def cell_text(c: GsmCell) -> str:
    head = f"GSM cell ARFCN {c.arfcn} @ {c.f_ref / 1e6:.1f} MHz, band {c.band}, " \
           f"BSIC {c.ncc}{c.bcc} (NCC {c.ncc}, BCC {c.bcc})"
    L = [head, "-" * len(head)]
    L.append(f"Sync: FCCH metric {c.fcch_metric:.2f}, SCH decoded {c.n_sch} of {c.n_sch_seen}, "
             f"FN {c.fn}")
    L.append(f"CFO: {c.cfo:+.0f} Hz, receiver clock error ~ {c.ppm:+.2f} ppm")
    L.append(f"RX level: {c.rx_dbfs:.1f} dBFS, SNR: {c.snr_db:.1f} dB")
    comb = max((b.combined for b in c.blocks), default=1)
    L.append(f"BCCH: {len(c.blocks)} of {c.n_blocks_seen} blocks decoded"
             + (f" ({', '.join(c.si_names)})" if c.blocks else "")
             + (", with soft combining" if comb > 1 else ""))
    i = c.info
    if i.mcc:
        L.append(f"  PLMN: {i.plmn}, LAC: {i.lac} (0x{i.lac:04x})"
                 + (f", Cell Identity: {i.ci} (0x{i.ci:04x})" if i.ci is not None else ""))
    if i.barred is not None:
        L.append(f"  cell barred: {'yes' if i.barred else 'no'}"
                 + (f", RXLEV-ACCESS-MIN {i.rxlev_access_min} dBm, reselect hysteresis "
                    f"{i.hysteresis_db} dB" if i.rxlev_access_min is not None else ""))
    if i.ccch_conf is not None:
        L.append(f"  CCCH-CONF {i.ccch_conf}, BS-AG-BLKS-RES {i.bs_ag_blks_res}, "
                 f"BS-PA-MFRMS {i.bs_pa_mfrms}, T3212 {i.t3212_h:g} h")
    if i.cell_arfcns is not None:
        L.append(f"  Cell ARFCNs (SI1): {_ranges(i.cell_arfcns)}")
    if i.neighbours:
        L.append(f"  Neighbour BCCH ARFCNs (SI2): {_ranges(i.neighbours)}")
    return "\n".join(L)


def to_dict(c: GsmCell) -> dict:
    i = c.info
    return {
        "arfcn": c.arfcn, "freq_hz": c.f_ref, "band": c.band, "bsic": c.bsic,
        "ncc": c.ncc, "bcc": c.bcc, "frame_number": c.fn, "cfo_hz": round(c.cfo, 1),
        "clock_ppm": round(c.ppm, 3), "rx_dbfs": round(float(c.rx_dbfs), 1),
        "snr_db": round(float(c.snr_db), 1), "fcch_metric": round(c.fcch_metric, 3),
        "sch_decoded": c.n_sch, "sch_seen": c.n_sch_seen,
        "plmn": i.plmn, "lac": i.lac, "ci": i.ci, "barred": i.barred,
        "rxlev_access_min_dbm": i.rxlev_access_min, "reselect_hysteresis_db": i.hysteresis_db,
        "ccch_conf": i.ccch_conf, "bs_ag_blks_res": i.bs_ag_blks_res,
        "bs_pa_mfrms": i.bs_pa_mfrms, "t3212_h": i.t3212_h,
        "cell_arfcns": i.cell_arfcns, "neighbours": i.neighbours,
        "messages": [{"fn": b.fn, "type": b.name, "hex": b.data.hex(),
                      "combined": b.combined} for b in c.blocks],
    }

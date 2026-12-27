"""Command line interface: python -m ltescan <command> ..."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import report
from .params import BANDS, BANDWIDTH_MHZ, auto_cfo_max, band_edges, earfcn_to_band, earfcn_to_freq, freq_to_earfcn


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def parse_freq(s: str) -> float:
    s = s.strip().lower()
    mult = 1.0
    for suf, m in (("ghz", 1e9), ("mhz", 1e6), ("khz", 1e3), ("g", 1e9), ("m", 1e6), ("k", 1e3)):
        if s.endswith(suf):
            s, mult = s[:-len(suf)], m
            break
    v = float(s) * mult
    if v < 1e5:          # bare number like 1842.5 -> MHz
        v *= 1e6
    return v


def add_sdr_args(p):
    g = p.add_argument_group("SDR (HackRF One, USRP B200/B210)")
    g.add_argument("--driver", default="auto", choices=["auto", "hackrf_transfer", "soapy", "uhd"],
                   help="auto: an attached HackRF, else an attached USRP B2xx; uhd: USRP "
                        "B200/B210 or a clone (SoapySDR + SoapyUHD); soapy: HackRF through "
                        "SoapySDR, or any device given with --device-args")
    g.add_argument("--lna", type=int, default=32, help="HackRF LNA/IF gain 0-40 dB (step 8)")
    g.add_argument("--vga", type=int, default=30, help="HackRF VGA/baseband gain 0-62 dB (step 2)")
    g.add_argument("--amp", action="store_true", help="HackRF: enable the RF amplifier (+14 dB)")
    g.add_argument("--gain", type=float,
                   help="USRP / other SoapySDR devices: overall RX gain in dB (B210: 0-76, "
                        "default 70%% of the range)")
    g.add_argument("--antenna", help="USRP: RX port (RX2 or TX/RX, default RX2)")
    g.add_argument("--channel", type=int, default=0, help="USRP B210: RX channel 0 (A) or 1 (B)")
    g.add_argument("--device-args", metavar="ARGS",
                   help="SoapySDR device arguments, e.g. driver=uhd,serial=31B92DD")
    g.add_argument("--serial", help="device serial number")
    g.add_argument("--hackrf-transfer", metavar="PATH",
                   help="path to hackrf_transfer (default: $HACKRF_TRANSFER, PATH, then the usual "
                        "install locations such as PothosSDR or radioconda)")
    g.add_argument("--ppm", type=parse_ppm, default=0.0, metavar="PPM|pps",
                   help="receiver clock error in ppm (tuning correction), or 'pps': measure "
                        "it from the USRP's PPS input (time_source=external, e.g. a GPS "
                        "module's PPS) and keep it up to date")
    g.add_argument("--pps-time", type=float, default=10.0, metavar="S",
                   help="with --ppm pps: seconds of PPS edges per estimate (default 10)")


def parse_ppm(v: str):
    if v.strip().lower() == "pps":
        return "pps"
    try:
        return float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{v}' is neither a number nor 'pps'")


def add_file_args(p):
    g = p.add_argument_group("IQ file instead of SDR")
    g.add_argument("--file", help="IQ file (.cs8 from hackrf_transfer, .cs16, .cf32, .npy)")
    g.add_argument("--format", choices=["cs8", "cs16", "cf32", "npy"])
    g.add_argument("--skip", type=float, default=0.0, help="skip the start of the file [s]")


def add_export_args(p):
    g = p.add_argument_group("Wireshark export (MAC-LTE framing)")
    g.add_argument("--pcap", metavar="FILE",
                   help="write decoded PDUs to a pcap file ('-' = stdout, e.g. | wireshark -k -i -)")
    g.add_argument("--udp", nargs="?", const="127.0.0.1:5847", metavar="HOST:PORT",
                   help="send decoded PDUs over UDP (default 127.0.0.1:5847; in Wireshark "
                        "capture on loopback and enable the mac_lte_udp heuristic)")
    g.add_argument("--paging", action="store_true",
                   help="also decode paging (PCCH); S-TMSI/IMSI are always masked")
    g.add_argument("--no-rar", action="store_true", help="do not decode random access responses")


def make_exporter(a):
    from .export import Exporter, PcapSink, UdpSink
    sinks = []
    if getattr(a, "pcap", None):
        sinks.append(PcapSink(a.pcap))
    if getattr(a, "udp", None):
        host, _, port = a.udp.rpartition(":")
        sinks.append(UdpSink(host or "127.0.0.1", int(port)))
    return Exporter(sinks) if sinks else None


def open_source(a):
    from .sdr import open_sdr
    pps = a.ppm == "pps"
    try:
        src = open_sdr(a.driver, exe=a.hackrf_transfer, lna=a.lna, vga=a.vga, amp=a.amp,
                       serial=a.serial, ppm=0.0 if pps else a.ppm, gain=a.gain,
                       antenna=a.antenna, channel=a.channel, device_args=a.device_args)
    except RuntimeError as e:
        raise SystemExit(f"error: {e}")
    log(f"receiver: {src.describe()}")
    src.log = log
    if pps:
        log(f"PPS: measuring the clock error ({a.pps_time:g} s) ...")
        try:
            src.start_pps(a.pps_time)
        except RuntimeError as e:
            raise SystemExit(f"error: {e}")
    rate = getattr(a, "rate", None)
    if rate and rate > src.max_rate:
        raise SystemExit(f"error: {rate / 1e6:g} Msps is above this receiver's maximum "
                         f"({src.max_rate / 1e6:g} Msps)")
    return src


def _wide_rate(src) -> float:
    """Sample rate for 15/20 MHz LTE cells: the native 30.72 Msps when the
    receiver can (USRP B2xx), else 20 Msps (HackRF; the outermost subcarriers
    then sit on the filter slope)."""
    return 30.72e6 if src.max_rate >= 30.72e6 else 20e6


def load_file(a, duration=None):
    from .sdr import read_iq
    _, meta = read_iq(a.file, a.format, max_samples=1)
    fs = a.rate or meta.get("sample_rate")
    if not fs:
        raise SystemExit("give --rate (no .json metadata file)")
    fc = meta.get("center_freq")
    freq, earfcn = getattr(a, "freq", None), getattr(a, "earfcn", None)
    if isinstance(freq, list):                     # scan: --freq may repeat
        freq = freq[0]
    if isinstance(earfcn, list):
        earfcn = earfcn[0]
    if freq:
        fc = parse_freq(freq)
    elif earfcn is not None:
        fc = earfcn_to_freq(earfcn)
    n = int(duration * fs) if duration else None
    x, _ = read_iq(a.file, a.format, max_samples=n, offset=int(a.skip * fs))
    return x, float(fs), (float(fc) if fc else None)


# --------------------------------------------------------------- commands
def cmd_bands(a):
    print(f"{'Band':>5} {'Duplex':>7} {'DL from MHz':>11} {'DL to MHz':>10} {'EARFCN':>13}")
    for b, (fl, off, lo, hi, dup) in sorted(BANDS.items()):
        f0, f1 = band_edges(b)
        print(f"{b:5d} {dup:>7} {f0 / 1e6:11.1f} {f1 / 1e6:10.1f} {lo:6d}-{hi:<6d}")


def cmd_earfcn(a):
    for v in a.values:
        if "." in v or v.lower().endswith(("m", "mhz", "g", "ghz")) or float(v) > 100000:
            f = parse_freq(v)
            e = freq_to_earfcn(f)
            print(f"{f / 1e6:.1f} MHz -> EARFCN {e if e is not None else 'none'}"
                  + (f" (band {earfcn_to_band(e)})" if e is not None else ""))
        else:
            e = int(v)
            print(f"EARFCN {e} -> {earfcn_to_freq(e) / 1e6:.1f} MHz (band {earfcn_to_band(e)})")


def cmd_record(a):
    from .sdr import write_iq
    fc = earfcn_to_freq(a.earfcn) if a.earfcn is not None else parse_freq(a.freq)
    src = open_source(a)
    n = int(a.duration * a.rate)
    log(f"recording {a.duration:.3f} s @ {fc / 1e6:.3f} MHz, {a.rate / 1e6:.2f} Msps ...")
    t_start = time.time()
    cap = src.capture(fc, a.rate, n, bb_filter=a.bw or 0.75 * a.rate)
    write_iq(a.out, cap.x, cap.fs, cap.fc,
             extra={"ppm_correction": src.ppm, "ppm_source": "pps" if src.pps else "given",
                    "start_time": t_start,
                    "receiver": src.describe()})
    p = 10 * np.log10(np.mean(np.abs(cap.x) ** 2) + 1e-20)
    peak = np.max(np.abs(np.concatenate([cap.x.real, cap.x.imag])))
    log(f"saved {a.out} ({len(cap.x)} samples), power {p:.1f} dBFS, peak {peak:.2f}"
        + ("  <-- CLIPPING, reduce the gain" if peak > 0.98 else ""))


def cmd_pps(a):
    """The receiver's clock error from its PPS input, edge by edge."""
    from .sdr import PpsClock, select_pps
    a.ppm = 0.0
    src = open_source(a)
    d = getattr(src, "dev", None)
    if d is None or not hasattr(d, "time_sources"):
        raise SystemExit("error: this receiver has no PPS input (needs a USRP: --driver uhd)")
    if a.rate:
        d.set_rate(a.rate)
    try:
        name = select_pps(d)
    except RuntimeError as e:
        raise SystemExit(f"error: {e}")
    log(f"PPS found on time source '{name}'")
    clk = PpsClock(lambda: d.hardware_time("PPS"), window=a.window)
    log(f"reading PPS edges for {a.duration:g} s (estimate over the last {a.window:g} s) ...")
    print(f"{'t [s]':>6} {'edge':>5} {'interval [s]':>14} {'ppm (1 s)':>10} {'ppm (fit)':>10}")
    t0 = time.monotonic()
    fits, singles = [], []
    lost = False
    while time.monotonic() - t0 < a.duration:
        if clk.poll():
            lost = False
            k, p = clk.edges[-1]
            prev = clk.edges[-2] if len(clk.edges) > 1 else None
            iv = one = ""
            if prev and k - prev[0] == 1:
                iv = f"{(p - prev[1]) / 1e9:.9f}"
                one = (p - prev[1] - 1e9) / 1e3
                singles.append(one)
                one = f"{one:+.3f}"
            fit = clk.estimate(min_span=2)
            if fit is not None:
                fits.append(fit)
            print(f"{time.monotonic() - t0:6.1f} {k:5d} {iv:>14} {one:>10} "
                  f"{f'{fit:+.4f}' if fit is not None else '':>10}", flush=True)
        elif clk.last_edge is None and time.monotonic() - t0 > 3:
            raise SystemExit("error: no PPS edges on the time input (is the GPS "
                             "receiving? its PPS output usually starts only with a fix)")
        elif clk.lost() and not lost:
            log("no PPS edge for 3 s")
            lost = True
        time.sleep(0.05)
    if not fits:
        raise SystemExit("error: too few PPS edges for an estimate")
    s = np.array(singles)
    log(f"clock error {fits[-1]:+.4f} ppm over the last {clk.span()} s"
        + (f"; 1-s intervals {s.mean():+.3f} ppm, s.d. {s.std():.3f} ppm, "
           f"range {s.min():+.3f}..{s.max():+.3f}" if len(s) > 1 else "")
        + f"; use --ppm {fits[-1]:+.3f}, or --ppm pps to track it")


def cmd_scan(a):
    from .scanner import Scanner
    sc = Scanner(cfo_max=a.cfo_max, ppm_hint=a.ppm_hint, log=log, decode_sib=a.sib,
                 keep_unconfirmed=a.all)
    t0 = time.time()
    if a.file:
        x, fs, fc = load_file(a, a.duration)
        if fc is None:
            raise SystemExit("give --freq (centre frequency of the recording)")
        res = sc.scan_buffer(x, fs, fc, a.band[0] if a.band else None, a.exhaustive, a.thresh)
    else:
        src = open_source(a)
        if a.band:
            from .scanner import ScanResult
            res = ScanResult()
            for b in a.band:
                r = sc.scan_band(src, b, a.rate, a.dwell, a.exhaustive, a.thresh)
                # adjacent bands can overlap (e.g. 28 and 20): keep one entry
                res.reports += [n for n in r.reports if not any(
                    o.sync.n_id == n.sync.n_id and abs(o.fc - n.fc) < 0.5e6
                    for o in res.reports)]
                res.carriers += r.carriers
                res.psd += r.psd
                res.tested += r.tested
                res.unconfirmed += r.unconfirmed
        else:
            freqs = [earfcn_to_freq(e) for e in (a.earfcn or [])] + [parse_freq(f) for f in (a.freq or [])]
            if not freqs:
                raise SystemExit("give --band, --earfcn or --freq")
            # MIB only needs the central 1.08 MHz -> 7.68 Msps unless SIB wanted
            rate = a.rate if (a.rate != 20e6 or a.sib) else 7.68e6
            res = sc.scan_freqs(src, freqs, rate, a.dwell)
    log(f"tested {res.tested} frequencies in {time.time() - t0:.1f} s"
        + (f"; skipped {res.unconfirmed} PSS/SSS detections without MIB (show: --all)"
           if res.unconfirmed else ""))
    print(report.scan_table(res.reports))
    if a.sib or a.verbose:
        for r in res.reports:
            print()
            print(report.cell_text(r))
    if a.json:
        report.save_json(a.json, res.reports)
        log(f"saved {a.json}")
    if a.plot and res.psd:
        report.plot_spectrum(a.plot, res.psd, res.carriers, res.reports)
        log(f"saved {a.plot}")


def cmd_cell(a):
    from .receiver import LteReceiver
    live = not a.file
    if live:
        fc = earfcn_to_freq(a.earfcn) if a.earfcn is not None else parse_freq(a.freq)
        src = open_source(a)
        fs = a.rate or 15.36e6
        log(f"capturing {a.duration:.3f} s @ {fc / 1e6:.3f} MHz, {fs / 1e6:.2f} Msps ...")
        t_start = time.time()
        cap = src.capture(fc, fs, int(a.duration * fs), bb_filter=0.75 * fs)
        x, fs, fc = cap.x, cap.fs, cap.fc
    else:
        x, fs, fc = load_file(a, a.duration)
        from .sdr import read_iq
        t_start = read_iq(a.file, a.format, max_samples=1)[1].get("start_time", time.time())
    cfo_max = a.cfo_max or auto_cfo_max(fc)
    rx = LteReceiver(x, fs, fc, cfo_max=cfo_max)
    cells = rx.search(tentative=True)
    if a.pci is not None:
        cells = [c for c in cells if c.n_id == a.pci]
    if not cells:
        print("No LTE cell found.")
        return 1
    ex = make_exporter(a)
    if ex:
        ex.t0 = t_start
    log("cells found: " + ", ".join(f"PCI {c.n_id} (PSS {c.pss_metric:.2f})" for c in cells))
    reports, unconfirmed = [], []
    for i, cell in enumerate(cells[:a.max_cells]):
        t0 = time.time()
        if ex:
            ex.tdd = cell.tdd
        kw = dict(on_pdu=ex, decode_rar=not a.no_rar, decode_paging=a.paging)
        rep = rx.analyze(cell, decode_sib=not a.no_sib, rnti_discovery=a.rnti,
                         max_subframes=a.max_subframes, **kw)
        # live capture too narrow for this cell: recapture once, wider
        wide = _wide_rate(src) if live else fs
        if (live and rep.mib and rep.mib.n_rb * 180e3 > 0.8 * fs and fs < wide
                and not a.no_sib):
            log(f"cell is {BANDWIDTH_MHZ[rep.mib.n_rb]} MHz wide - recapturing @ "
                f"{wide / 1e6:g} Msps")
            if ex:
                ex.t0 = time.time()
            cap = src.capture(fc, wide, int(a.duration * wide), bb_filter=wide)
            rx2 = LteReceiver(cap.x, cap.fs, fc, cfo_max=cfo_max)
            c2 = [c for c in rx2.search(tentative=True) if c.n_id == cell.n_id]
            if c2:
                rep = rx2.analyze(c2[0], decode_sib=True, rnti_discovery=a.rnti,
                                  max_subframes=a.max_subframes, **kw)
        log(f"analysis of PCI {cell.n_id}: {time.time() - t0:.1f} s")
        if (i or cell.tentative) and rep.mib is None and not a.all:
            # weaker PSS/SSS detection that no PBCH CRC confirms: may be a
            # residue of the strongest cell, so keep it to a single line
            unconfirmed.append(cell)
            continue
        reports.append(rep)
        if reports[1:]:
            print()
        print(report.cell_text(rep, show_dci=a.dci))
        if a.plot:
            Path(a.plot).mkdir(parents=True, exist_ok=True)
            d = rep.diag
            if d.get("frame"):
                report.plot_cell(str(Path(a.plot) / f"pci{cell.n_id}"),
                                 np.concatenate(d["frame"], axis=0),
                                 d.get("pbch"), d.get("pdsch"), d.get("h"))
                log(f"plots saved in {a.plot}")
    if not reports:
        print("No LTE cell found.")
    if unconfirmed:
        print()
        print("Unconfirmed weaker detections (PSS/SSS only, MIB not decoded; show with --all): "
              + ", ".join(f"PCI {c.n_id} (PSS {c.pss_metric:.2f}, SSS margin {c.sss_margin:.2f})"
                          for c in unconfirmed))
    if a.json:
        report.save_json(a.json, reports)
        log(f"saved {a.json}")
    if ex:
        ex.close()
        log(f"exported {ex.count} PDUs")
    return 0 if reports else 1


def cmd_monitor(a):
    """Repeated capture -> decode -> export loop."""
    from .receiver import LteReceiver
    from .sdr import read_iq
    ex = make_exporter(a)
    if ex is None:
        log("note: no --pcap/--udp given, PDUs are only counted")
    live = not a.file
    if live:
        fc = earfcn_to_freq(a.earfcn) if a.earfcn is not None else parse_freq(a.freq)
        src = open_source(a)
        src.agc_max = src.agc_gain             # the AGC never goes above the requested gain
        fs = a.rate or 15.36e6
        file_x = None
    else:
        file_x, fs, fc = load_file(a)
        file_t0 = read_iq(a.file, a.format, max_samples=1)[1].get("start_time", time.time())
    cfo_max = a.cfo_max or auto_cfo_max(fc)
    pci = a.pci
    tot = {"bursts": 0, "pdus": 0, "SI": 0, "RAR": 0, "PCH": 0}
    seen_rntis: dict = {}              # C-RNTI -> (first burst, last burst)
    last_cfo = None
    per_burst: list = []
    csv_f = _monitor_csv(a.csv) if getattr(a, "csv", None) else None
    n = 0
    pos = 0
    try:
        while not a.count or n < a.count:
            n += 1
            if live:
                t_cap = time.time()
                cap = src.capture(fc, fs, int(a.burst * fs), bb_filter=0.8 * fs)
                x = cap.x
            else:
                m = int(a.burst * fs)
                if pos + m > len(file_x):
                    break
                x = file_x[pos:pos + m]
                t_cap = file_t0 + pos / fs
                pos += m
            if live:
                _monitor_agc(src, x)
            rx = LteReceiver(x, fs, fc, cfo_max=cfo_max)
            cells = rx.search(max_cells=3)
            cell = next((c for c in cells if pci is None or c.n_id == pci), None)
            refound = False
            if cell is None and pci is not None and last_cfo is not None:
                # the search looks for further cells only near the CFO of the
                # strongest one; a phantom with another CFO then hides the
                # followed cell. Search again around the cell's last CFO.
                from .dsp import mix
                rx2 = LteReceiver(mix(x, -last_cfo, fs), fs, fc, cfo_max=3e3)
                cells2 = rx2.search(max_cells=6, pmr_min=4.0)
                cell = next((c for c in cells2 if c.n_id == pci), None)
                if cell is not None:
                    rx, refound = rx2, True
            stamp = time.strftime("%H:%M:%S", time.localtime(t_cap))
            if cell is None:
                seen = ", ".join(f"PCI {c.n_id}" for c in cells) or "nothing"
                print(f"{stamp} burst {n}: no cell" + (f" (PCI {pci}; found {seen})"
                                                       if pci is not None else ""), flush=True)
                continue
            pci = cell.n_id
            if not refound:
                last_cfo = cell.cfo
            counts = {"SI": 0, "RAR": 0, "PCH": 0, "BCH": 0}

            def on_pdu(kind, rnti, sfn, sf, payload, t_off):
                counts[kind] = counts.get(kind, 0) + 1
                if ex:
                    ex(kind, rnti, sfn, sf, payload, t_off)
            if ex:
                ex.t0, ex.tdd = t_cap, cell.tdd
            rep = rx.analyze(cell, rnti_discovery=a.rnti, on_pdu=on_pdu,
                             decode_rar=not a.no_rar, decode_paging=a.paging)
            if (live and rep.mib and not a.rate and rep.mib.n_rb * 180e3 > 0.8 * fs
                    and fs < _wide_rate(src)):
                fs = _wide_rate(src)
                log(f"cell is {BANDWIDTH_MHZ[rep.mib.n_rb]} MHz wide - next bursts @ "
                    f"{fs / 1e6:g} Msps")
            tot["bursts"] += 1
            tot["pdus"] += sum(counts.values())
            for k in ("SI", "RAR", "PCH"):
                tot[k] += counts[k]
            print(report.burst_line(stamp, n, rep, counts), flush=True)
            conf = rep.confirmed_rntis()
            new = [r for r in conf if r not in seen_rntis]
            for r in conf:
                seen_rntis[r] = (seen_rntis.get(r, (n, n))[0], n)
            per_burst.append(len(conf))
            if csv_f:
                _monitor_csv_row(csv_f, t_cap, n, rep, counts, len(conf), len(new),
                                 len(seen_rntis))
    except KeyboardInterrupt:
        pass
    finally:
        if ex:
            ex.close()
        if csv_f:
            csv_f.close()
    log(f"{tot['bursts']} bursts, {tot['pdus']} PDUs "
        f"(SI {tot['SI']}, RAR {tot['RAR']}, paging {tot['PCH']})")
    if a.rnti and per_burst:
        multi = sum(1 for f, l in seen_rntis.values() if l > f)
        log(f"C-RNTIs: {np.mean(per_burst):.1f} per burst on average, {len(seen_rntis)} distinct "
            f"in the session ({multi} seen in more than one burst)")
    return 0


CSV_FIELDS = ["time", "burst", "pci", "sfn", "rsrp_dbfs", "sinr_db", "cfi", "cce_load",
              "prb_dl_dci", "prb_dl_energy", "ul_rb_per_sf", "c_rnti", "c_rnti_new",
              "c_rnti_distinct", "si", "rar", "paging", "subframes"]


def _monitor_csv(path, fields=CSV_FIELDS):
    import os
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    f = open(path, "a", encoding="utf-8", newline="")
    if new:
        f.write(",".join(fields) + "\n")
    return f


def _monitor_csv_row(f, t, n, rep, counts, n_rnti, n_new, n_distinct):
    def avg(v, scale=1.0):
        return f"{np.mean(v) * scale:.3f}" if v else ""
    cfi = rep.cfi_hist.most_common(1)[0][0] if rep.cfi_hist else ""
    row = [time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)), n, rep.sync.n_id,
           rep.mib.sfn if rep.mib else "", f"{rep.rsrp_dbfs:.1f}", f"{rep.snr_db:.1f}", cfi,
           avg(rep.cce_load), avg(rep.prb_dl), avg(rep.prb_energy), avg(rep.ul_prbs), n_rnti,
           n_new, n_distinct, counts.get("SI", 0), counts.get("RAR", 0), counts.get("PCH", 0),
           rep.subframes]
    f.write(",".join(str(v) for v in row) + "\n")
    f.flush()


def _monitor_agc(src, x):
    """Lower the receiver gain (HackRF VGA, USRP overall gain) by 6 dB when a
    burst clips (clipping breaks synchronisation and decoding), raise it back
    by 2 dB when there is plenty of headroom."""
    g = src.agc_gain
    if g is None:
        return
    peak = float(np.max(np.abs(np.concatenate([x.real, x.imag])))) if len(x) else 0.0
    g_max = src.agc_max if src.agc_max is not None else g
    if peak > 0.98 and g > 0:
        src.agc_gain = max(0, g - src.agc_step)
        log(f"clipping: {src.agc_name} gain lowered to {src.agc_gain:g} dB")
    elif peak < 0.25 and g < g_max:
        src.agc_gain = min(g_max, g + 2)


def _nr_plan(a, fs):
    """List of captures (centre frequency, SCS, GSCNs or None = all)."""
    from .nr.params import NR_BANDS, arfcn_to_freq, gscn_to_freq
    scs = int(a.scs * 1000) if a.scs else None
    if a.band:
        name = a.band.lower()
        name = name if name.startswith("n") else "n" + name
        if name not in NR_BANDS:
            raise SystemExit(f"unknown NR band {a.band} (known: {', '.join(NR_BANDS)})")
        b = NR_BANDS[name]
        s = scs or b.scs
        reach = 0.4 * fs - 120 * s - (a.cfo_max or max(15e3, 20e-6 * b.dl_hi))
        todo = b.gscns()
        plan = []
        while todo:
            fc = gscn_to_freq(todo[0]) + reach
            grp = [g for g in todo if abs(gscn_to_freq(g) - fc) <= reach]
            plan.append((fc, s, grp))
            todo = [g for g in todo if g not in grp]
        return plan
    if a.gscn:
        # tune 2 MHz away so that the HackRF DC spike misses the SSB centre
        return [(gscn_to_freq(a.gscn) + 2e6, scs, [a.gscn])]
    if a.arfcn:
        return [(arfcn_to_freq(a.arfcn) + 2e6, scs, None)]
    if not a.freq:
        raise SystemExit("give --freq, --gscn, --arfcn or --band")
    return [(parse_freq(a.freq), scs, None)]


def cmd_nr(a):
    """5G NR SS/PBCH block search and MIB decoding."""
    import json
    from .nr import report as nrrep
    from .nr.search import ssb_search
    t0 = time.time()
    cells = []

    def merge(found):
        for c in found:
            old = next((o for o in cells if o.n_id == c.n_id
                        and abs(o.f_ref + o.cfo - c.f_ref - c.cfo) < c.scs), None)
            if old is None:
                cells.append(c)
            elif (c.confirmed, c.rsrp_dbfs) > (old.confirmed, old.rsrp_dbfs):
                cells[cells.index(old)] = c

    if a.file:
        x, fs, fc = load_file(a, a.duration)
        if fc is None:
            raise SystemExit("give --freq (no .json metadata file)")
        scs = int(a.scs * 1000) if a.scs else None
        merge(ssb_search(x, fs, fc, scs=scs, gscns=[a.gscn] if a.gscn else None,
                         cfo_max=a.cfo_max, log=log))
    else:
        fs = a.rate
        dur = a.duration or 0.045
        plan = _nr_plan(a, fs)
        src = open_source(a)
        for i, (fc, scs, grp) in enumerate(plan):
            log(f"capturing {dur:.3f} s @ {fc / 1e6:.3f} MHz, {fs / 1e6:.2f} Msps ...")
            cap = src.capture(fc, fs, int(dur * fs), bb_filter=0.75 * fs)
            found = ssb_search(cap.x, cap.fs, fc, scs=scs, gscns=grp, cfo_max=a.cfo_max,
                               log=None if a.band else log)
            merge(found)
            if a.band:
                conf = [c for c in found if c.confirmed]
                log(f"[{i + 1}/{len(plan)}] {fc / 1e6:.1f} MHz: "
                    + (", ".join(f"PCI {c.n_id} @ {c.f_ref / 1e6:.2f} MHz" for c in conf)
                       or "-"))
    cells.sort(key=lambda c: (not c.confirmed, c.f_ref, -c.rsrp_dbfs))
    sib1 = {}
    if a.si:
        a.sib1 = True
    if a.sib1:
        sib1 = _nr_sib1(a, cells, x if a.file else None, fs, fc if a.file else None,
                        None if a.file else src)
    shown = [c for c in cells if c.confirmed or a.all]
    hidden = len(cells) - len(shown)
    note = (f"({hidden} SSB detection(s) without a valid PBCH CRC hidden; --all shows them)"
            if hidden else "")
    if not shown:
        print("No NR cell found." + (" " + note if note else ""))
        return 1
    if len(shown) > 1:
        print(nrrep.scan_table(shown))
        print()
    for c in shown:
        print(nrrep.cell_text(c))
        if id(c) in sib1:
            print(nrrep.sib1_text(sib1[id(c)]))
        print()
    if note:
        print(note)
    if a.json:
        out = []
        for c in shown:
            d = nrrep.to_dict(c)
            if id(c) in sib1:
                d["sib1"] = nrrep.sib1_dict(sib1[id(c)])
            out.append(d)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        log(f"saved {a.json}")
    if a.pcap:
        _nr_pcap(a.pcap, [c for c in shown if c.confirmed], sib1)
    log(f"done in {time.time() - t0:.1f} s")
    return 0


def _nr_sib1(a, cells, x, fs, fc, src) -> dict:
    """SIB1 of every confirmed cell that has a CORESET#0: from the file, or
    from a new capture centred on CORESET#0 (SSBs found again for timing)."""
    from .nr.pdcch import coreset0
    from .nr.search import ssb_search
    from .nr.sib1 import Sib1Result, decode_si, decode_sib1
    out = {}
    for c in cells:
        if not c.confirmed or not c.mib.sib1_present:
            continue
        if src is None:
            r = out[id(c)] = decode_sib1(x, fs, fc, c, log=log)
            if a.si and r.sib1 is not None:
                r.si = decode_si(x, fs, fc, c, r, log=log)
            continue
        c0 = coreset0(c.mib, c.f_ref, c.scs)
        if c0 is None:
            out[id(c)] = decode_sib1(np.zeros(1, np.complex64), fs, c.f_ref, c)
            continue
        # keep the HackRF DC spike off the CORESET centre when there is room
        off = 0.5e6 if c0.bandwidth / 2 + 0.5e6 <= 0.47 * fs else 0.0
        fc2 = c0.f_center + off
        log(f"PCI {c.n_id}: capturing {a.sib1_duration:.2f} s @ {fc2 / 1e6:.3f} MHz "
            f"(CORESET#0 {c0.n_rb} RB x {c0.scs // 1000} kHz) ...")
        cap = src.capture(fc2, fs, int(a.sib1_duration * fs),
                          bb_filter=min(c0.bandwidth + 2 * off + 1e6, fs))
        again = [d for d in ssb_search(cap.x, cap.fs, fc2, scs=c.scs, gscns=[c.gscn],
                                       cfo_max=abs(c.cfo) + 5e3)
                 if d.n_id == c.n_id and d.confirmed]
        if not again:
            r = Sib1Result(c.n_id, c0)
            r.error = "cell not found again in the SIB1 capture"
            out[id(c)] = r
            continue
        r = out[id(c)] = decode_sib1(cap.x, cap.fs, fc2, again[0], log=log)
        if not a.si or r.sib1 is None or not r.sib1.si:
            continue
        # SI messages: every window of the longest period inside one capture
        w_s = (r.sib1.si_window_slots or 0) * 1e-3 / 2 ** c0.mu
        need = max(p for p, _ in r.sib1.si) * 10e-3 + w_s + 30e-3
        dur = min(max(need, a.sib1_duration), a.si_max_duration)
        if dur > a.sib1_duration + 1e-3:
            log(f"PCI {c.n_id}: capturing {dur:.2f} s for SI messages ...")
            cap = src.capture(fc2, fs, int(dur * fs),
                              bb_filter=min(c0.bandwidth + 2 * off + 1e6, fs))
            again = [d for d in ssb_search(cap.x, cap.fs, fc2, scs=c.scs, gscns=[c.gscn],
                                           cfo_max=abs(c.cfo) + 5e3)
                     if d.n_id == c.n_id and d.confirmed]
        if again:
            r.si = decode_si(cap.x, cap.fs, fc2, again[0], r, log=log)
    return out


def _nr_pcap(path, cells, sib1):
    """MIB (BCCH-BCH), SIB1 and SI (BCCH-DL-SCH) records for Wireshark's NR RRC."""
    from .coding import bits_to_bytes
    from .export import PcapSink
    from .nr.pbch import mib_bits
    sink = PcapSink(path)
    t = time.time()
    for c in cells:
        sink.send(bits_to_bytes(mib_bits(c.mib)), t, b"nr-rrc.bcch.bch")
        r = sib1.get(id(c))
        if r is not None and r.payload is not None:
            sink.send(r.payload, t, b"nr-rrc.bcch.dl.sch")
        for m in (r.si if r is not None else []):
            if m.payload is not None:
                sink.send(m.payload, t, b"nr-rrc.bcch.dl.sch")
    sink.close()
    log(f"saved {sink.count} NR RRC messages to {path}")


def cmd_gsm(a):
    """GSM cell scan: BSIC, frame number and System Information."""
    import json
    from .gsm import report as rep
    from .gsm.params import BANDS as GSM_BANDS, arfcn_to_freq
    from .gsm.search import gsm_search, plan_captures
    t0 = time.time()
    only = None
    if a.arfcn:
        for n in a.arfcn:
            try:
                arfcn_to_freq(n)
            except ValueError as e:
                raise SystemExit(f"error: {e}")
        only = a.arfcn
    elif a.band:
        only = [n for b in a.band for n in GSM_BANDS[b]]
    cells = []                                   # (cell, host time of the capture start)
    if a.file:
        x, fs, fc = load_file(a, a.duration)
        if fc is None:
            raise SystemExit("give --freq (no .json metadata file)")
        cells = [(c, t0) for c in gsm_search(x, fs, fc, only, a.cfo_max)]
    else:
        single = a.arfcn and len(a.arfcn) == 1
        fs = a.rate or (4e6 if single else 20e6)
        if a.freq:
            plan = [(parse_freq(a.freq), only)]
        elif only:
            plan = plan_captures(only, fs)
        else:
            raise SystemExit("give --band, --arfcn or --freq")
        a.rate = fs
        dur = a.duration or 2.0
        src = open_source(a)
        for i, (fc, grp) in enumerate(plan):
            log(f"capturing {dur:.2f} s @ {fc / 1e6:.3f} MHz, {fs / 1e6:.2f} Msps ...")
            t = time.time()
            cap = src.capture(fc, fs, int(dur * fs), bb_filter=0.75 * fs)
            clip = max(cap.x.real.max(), -cap.x.real.min(), cap.x.imag.max(), -cap.x.imag.min())
            if clip > 0.98:
                log("  clipping: lower the gain (--lna/--vga or --gain) to hear weak cells")
            found = gsm_search(cap.x, cap.fs, fc, grp, a.cfo_max)
            cells += [(c, t) for c in found]
            log(f"[{i + 1}/{len(plan)}] {fc / 1e6:.1f} MHz: "
                + (", ".join(f"ARFCN {c.arfcn}" for c in found if c.confirmed) or "-"))
    shown = [(c, t) for c, t in cells if c.confirmed or a.all]
    hidden = len(cells) - len(shown)
    note = (f"({hidden} detection(s) with a single SCH and no BCCH hidden; --all shows them)"
            if hidden else "")
    if a.pcap or a.udp:
        _gsm_export(a, shown)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump([rep.to_dict(c) for c, _ in shown], f, indent=2)
        log(f"saved {a.json}")
    if not shown:
        print("No GSM cell found." + (" " + note if note else ""))
        return 1
    order = sorted((c for c, _ in shown), key=lambda c: (c.f_ref, -c.rx_dbfs))
    print(rep.scan_table(order))
    if a.verbose or a.arfcn or len(order) == 1:
        for c in order:
            print("\n" + rep.cell_text(c))
    if note:
        print(note)
    best = [c for c in order if c.blocks]
    if best:
        w = np.array([10 ** (min(c.snr_db, 20) / 10) for c in best])
        print(f"estimated receiver clock error: "
              f"{float(np.sum(w * [c.ppm for c in best]) / w.sum()):+.2f} ppm")
    log(f"done in {time.time() - t0:.1f} s")
    return 0


def _gsm_sinks(a):
    """(send(frame, time), close()) for --pcap and --udp in GSMTAP framing."""
    from .export import PcapSink, UdpSink
    sinks, sends = [], []
    if a.pcap:
        pcap = PcapSink(a.pcap)
        sinks.append(pcap)
        sends.append(lambda f, t: pcap.send(f, t, b"gsmtap"))
    if a.udp:
        host, _, port = a.udp.rpartition(":")
        udp = UdpSink(host or "127.0.0.1", int(port), signature=b"")
        sinks.append(udp)
        sends.append(udp.send)

    def send(frame, t):
        for f in sends:
            f(frame, t)

    def close():
        for k in sinks:
            k.close()
    return send, close


def _gsm_export(a, cells):
    """Decoded BCCH blocks as GSMTAP, in time order."""
    from .export import gsmtap_frame
    send, close = _gsm_sinks(a)
    out = sorted(((t + b.t, c, b) for c, t in cells for b in c.blocks), key=lambda v: v[0])
    for ts, c, b in out:
        send(gsmtap_frame(b.data, c.arfcn, b.fn, signal_db=c.rx_dbfs, snr_db=c.snr_db), ts)
    close()
    log(f"exported {len(out)} BCCH blocks (GSMTAP)")


GSM_CSV = ["time", "arfcn", "bsic", "fn", "rx_dbfs", "snr_db", "bcch_ok", "bcch_seen", "ccch_ok",
           "ccch_seen", "ccch_load", "paging_blocks", "paged_tmsi", "paged_imsi", "assign_cs",
           "assign_ps", "rejects", "ta_max", "lost"]


def _gsm_status(tr, st, fn, t, csv):
    """One status line (and CSV row) for the interval that ends at time t."""
    clock = time.strftime("%H:%M:%S", time.localtime(t))
    if tr.cell is None and not st.snr:
        log(f"{clock} ARFCN {tr.arfcn}: no cell, searching ...")
    else:
        m, (b_ok, b_n), (c_ok, c_n) = st.messages, st.blocks["BCCH"], st.blocks["CCCH"]
        snr = np.mean(st.snr) if st.snr else float("nan")
        load = st.ccch_load
        log(f"{clock} FN {fn} RX {np.mean(st.level) if st.level else float('nan'):6.1f} dBFS "
            f"SNR {snr:5.1f} dB | BCCH {b_ok}/{b_n} CCCH {c_ok}/{c_n}"
            + (f" load {100 * load:3.0f}%" if load is not None else "")
            + f" | paging {m.get('PAG', 0)} (TMSI {st.tmsi}, IMSI {st.imsi})"
            f" | assignments CS {st.cs} PS {st.ps}"
            + (f", TA {min(st.ta)}-{max(st.ta)}" if st.ta else "")
            + (f", rejects {m['REJ']}" if m.get("REJ") else "")
            + (f" | sync lost {st.lost}x" if st.lost else ""))
    if csv:
        def f(v, fmt):
            return format(v, fmt) if v is not None else ""
        row = [time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)), tr.arfcn,
               f(tr.bsic, "o"), fn if fn is not None else "",
               f(np.mean(st.level) if st.level else None, ".1f"),
               f(np.mean(st.snr) if st.snr else None, ".1f"), *st.blocks["BCCH"],
               *st.blocks["CCCH"], f(st.ccch_load, ".3f"), st.messages.get("PAG", 0), st.tmsi,
               st.imsi, st.cs, st.ps, st.messages.get("REJ", 0), max(st.ta) if st.ta else "",
               st.lost]
        csv.write(",".join(str(v) for v in row) + "\n")
        csv.flush()


def cmd_gsm_monitor(a):
    """Continuous reception of one GSM cell: BCCH, paging, assignments."""
    from .export import GSMTAP_BCCH, GSMTAP_CCCH, gsmtap_frame
    from .gsm.monitor import Stats, Tracker
    from .gsm.params import arfcn_to_freq
    from .gsm.search import plan_captures
    from .sdr import threaded
    try:
        f_ref = arfcn_to_freq(a.arfcn)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    if a.file:
        x, fs, fc = load_file(a)
        fc = fc or f_ref
        n = int(0.25 * fs)
        pieces = (x[i:i + n] for i in range(0, len(x), n))
        t_start = time.time()
    else:
        fs = a.rate = a.rate or 4e6
        (fc, _), = plan_captures([a.arfcn], fs)
        src = open_source(a)
        for _ in range(8):                           # the gain is fixed while streaming
            g = src.agc_gain
            _monitor_agc(src, src.capture(fc, fs, int(0.1 * fs), bb_filter=0.75 * fs).x)
            if src.agc_gain == g:
                break
        pieces = threaded(src.stream(fc, fs, int(0.25 * fs), bb_filter=0.75 * fs))
        t_start = None
        log(f"receiving ARFCN {a.arfcn} ({f_ref / 1e6:.1f} MHz) at {fs / 1e6:g} Msps, "
            "Ctrl+C stops")
    if not (a.pcap or a.udp):
        log("note: no --pcap/--udp given, messages are only counted")
    csv = _monitor_csv(a.csv, GSM_CSV) if a.csv else None
    send, close = _gsm_sinks(a)
    tr = Tracker(a.arfcn, fs, fc, a.cfo_max, int(a.bsic, 8) if a.bsic else None)
    total, exported, fn, described, n_in = Stats(), 0, None, False, 0
    next_report = a.interval

    def report():
        nonlocal total
        st, tr.stats = tr.stats, Stats()
        _gsm_status(tr, st, fn, t_start + n_in / fs, csv)
        for k, v in st.messages.items():
            total.messages[k] = total.messages.get(k, 0) + v
        for k in ("tmsi", "imsi", "cs", "ps", "lost"):
            setattr(total, k, getattr(total, k) + getattr(st, k))

    try:
        for x in pieces:
            if x is None:
                tr.gap()
                continue
            n_in += len(x)
            if t_start is None:
                t_start = time.time() - len(x) / fs
            for b in tr.feed(x):
                fn = b.fn
                if (a.pcap or a.udp) and (b.info.kind not in ("idle", "other") or a.idle):
                    send(gsmtap_frame(b.data, a.arfcn, b.fn,
                                      GSMTAP_BCCH if b.channel == "BCCH" else GSMTAP_CCCH,
                                      signal_db=tr.cell.rx_dbfs if tr.cell else 0,
                                      snr_db=tr.cell.snr_db if tr.cell else 0), t_start + b.t)
                    exported += 1
            i = tr.info
            if not described and tr.cell and i.ci is not None:
                described = True
                log(f"cell: BSIC {tr.cell.ncc}{tr.cell.bcc}, PLMN {i.plmn}, LAC {i.lac}, "
                    f"CI {i.ci}, CCCH-CONF {i.ccch_conf}, clock error {tr.cell.ppm:+.2f} ppm")
            if n_in / fs >= next_report:
                report()
                next_report += a.interval
            if a.duration and n_in / fs >= a.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        pieces.close()
        close()
        if t_start is not None and any(v[1] for v in tr.stats.blocks.values()):
            report()
        if csv:
            csv.close()
    m = total.messages
    log(f"{n_in / fs:.0f} s, {sum(m.values())} blocks: SI {m.get('SI', 0)}, paging "
        f"{m.get('PAG', 0)} (TMSI {total.tmsi}, IMSI {total.imsi}, masked), assignments CS "
        f"{total.cs} PS {total.ps}, idle {m.get('idle', 0)}; exported {exported}")
    if not m:
        log(f"no GSM cell decoded on ARFCN {a.arfcn}")
        return 1
    return 0


def cmd_nrload(a):
    """NR downlink PRB occupancy (energy, TDD aware) of one cell's carrier."""
    import json
    from .nr import load as L
    from .nr.pdcch import coreset0
    from .nr.search import ssb_search
    from .nr.sib1 import decode_sib1, frame_refs, frames_in
    t0 = time.time()
    if a.file:
        x, fs, fc = load_file(a, a.duration)
        if fc is None:
            raise SystemExit("give --freq (no .json metadata file)")
        src = None
    else:
        fs = a.rate
        plan = _nr_plan(a, fs)
        if len(plan) != 1:
            raise SystemExit("nrload follows one cell: give --gscn, --arfcn or --freq")
        fc, scs_plan, grp = plan[0]
        src = open_source(a)
        log(f"capturing 0.1 s @ {fc / 1e6:.3f} MHz to find the cell ...")
        x = src.capture(fc, fs, int(0.1 * fs), bb_filter=0.75 * fs).x
    cells = [c for c in ssb_search(x, fs, fc, gscns=[a.gscn] if a.gscn else None,
                                   cfo_max=a.cfo_max) if c.confirmed]
    if a.pci is not None:
        cells = [c for c in cells if c.n_id == a.pci]
    if not cells:
        print("No NR cell found.")
        return 1
    cell = cells[0]
    c0 = coreset0(cell.mib, cell.f_ref, cell.scs)
    ref_fc = fc
    if src is not None:
        # reference capture: CORESET#0 (SIB1 -> carrier) or the SSB
        ref_fc = (c0.f_center + 0.5e6) if c0 else cell.f_ref + 1e6

    if src is not None:
        src.agc_max = src.agc_gain

    def capture(fc_):
        for _ in range(3):
            cap = src.capture(fc_, fs, int(a.burst * fs), bb_filter=fs)
            peak = float(np.max(np.abs(np.concatenate([cap.x.real, cap.x.imag]))))
            if peak <= 0.98 or not src.agc_gain:
                break
            # clipping spreads energy over every PRB: lower the gain, again
            _monitor_agc(src, cap.x)
        return cap.x

    def sync(xr, fcr):
        found = [c for c in ssb_search(xr, fs, fcr, scs=cell.scs, gscns=[cell.gscn],
                                       cfo_max=abs(cell.cfo) + 5e3)
                 if c.n_id == cell.n_id and c.confirmed]
        if not found:
            return None, None
        c = found[0]
        frames = frames_in(frame_refs(c, c.scs), len(xr) / fs)
        t_frame = next((f.t for f in frames if f.t >= 0), None)
        return c, t_frame

    xr = capture(ref_fc) if src is not None else x
    cref, t_frame = sync(xr, ref_fc)
    if cref is None and src is not None:
        xr, ref_fc = x, fc                  # the capture the cell was found in
        cref, t_frame = sync(xr, ref_fc)
    if cref is None:
        print(f"PCI {cell.n_id}: not found again in the reference capture")
        return 1
    # carrier PRB grid: from SIB1, else the common RB grid of the SSB (k_SSB),
    # else aligned to the SSB itself
    scs = cell.mib.scs_common if cell.mib.sib1_present else cell.scs
    car_lo, car_rb, label = None, None, "SSB grid"
    if c0 is not None:
        r = decode_sib1(xr, fs, ref_fc, cref)
        if r.sib1 is not None and r.carriers():
            cs, car_rb, car_lo, _ = r.carriers()[0]
            scs = cs * 1000
            label = f"carrier {car_lo / 1e6:.3f}-{(car_lo + 12 * car_rb * scs) / 1e6:.3f} MHz"
    if car_lo is None:
        grid0 = cell.f_ref - 120 * cell.scs - (cell.mib.k_ssb * 15000 if c0 else 0)
        half = int(0.42 * fs / (12 * scs))
        car_lo, car_rb = grid0 - half * 12 * scs, 2 * half + 20
    band_w = int(0.8 * fs / (12 * scs))

    def ref_band(fcr):
        p0 = max(0, int(np.ceil((fcr - 0.4 * fs - car_lo) / (12 * scs))))
        p1 = min(car_rb, int((fcr + 0.4 * fs - car_lo) // (12 * scs)))
        return L.Band(car_lo + 12 * scs * p0, p1 - p0, scs, p0)

    chunks = []
    if a.sweep and src is not None:
        for p0 in range(0, car_rb, band_w):
            p1 = min(car_rb, p0 + band_w)
            chunks.append(L.Band(car_lo + 12 * scs * p0, p1 - p0, scs, p0))
    csv_f = None
    if a.csv:
        import os
        new = not os.path.exists(a.csv) or os.path.getsize(a.csv) == 0
        csv_f = open(a.csv, "a", encoding="utf-8", newline="")
        if new:
            csv_f.write("time,round,pci,part,prb_lo,prb_hi,f_lo_mhz,f_hi_mhz,aligned,quality,"
                        "dl_slots,dl_use,tdd\n")
    use_acc = np.zeros(car_rb)
    use_n = np.zeros(car_rb)
    n_round = 0
    try:
        while not a.count or n_round < a.count:
            n_round += 1
            if n_round > 1 and src is not None:
                xr = capture(ref_fc)
                cref, t_frame = sync(xr, ref_fc)
                if cref is None:
                    print(f"round {n_round}: PCI {cell.n_id} not found", flush=True)
                    continue
            stamp = time.strftime("%H:%M:%S")
            rb = ref_band(ref_fc)
            ref = L.measure(xr, fs, ref_fc, rb, t_frame, cfo=cref.cfo)
            pattern = ref.pattern
            results = [("SSB", ref)]
            for i, b in enumerate(chunks):
                fcc = b.f_center
                xc = capture(fcc)
                results.append((f"{i + 1}", L.measure(xc, fs, fcc, b, None, pattern=pattern,
                                                       cfo=cref.cfo)))
            band_txt = cell.band
            print(f"{stamp} round {n_round}: PCI {cell.n_id} {band_txt}, {label} "
                  f"({car_rb} PRB x {scs // 1000} kHz), TDD {pattern.slots(scs)}", flush=True)
            tot_u = tot_w = 0.0
            for name, r in results:
                b = r.band
                mark = "" if r.aligned else "  (not aligned)"
                print(f"   {name:>3} PRB {b.prb0:3d}-{b.prb0 + b.n_rb - 1:3d} "
                      f"{b.f_low / 1e6:8.2f}-{b.f_high / 1e6:8.2f} MHz  [{L.bar(r.mean_use)}] "
                      f"{r.mean_use * 100:3.0f}%{mark}", flush=True)
                if r.aligned and (name != "SSB" or not chunks):
                    tot_u += r.mean_use * b.n_rb
                    tot_w += b.n_rb
                    use_acc[b.prb0:b.prb0 + b.n_rb] += r.use
                    use_n[b.prb0:b.prb0 + b.n_rb] += 1
                if csv_f:
                    csv_f.write(",".join(str(v) for v in (
                        time.strftime("%Y-%m-%dT%H:%M:%S"), n_round, cell.n_id, name, b.prb0,
                        b.prb0 + b.n_rb - 1, f"{b.f_low / 1e6:.3f}", f"{b.f_high / 1e6:.3f}",
                        int(r.aligned), f"{r.align_quality:.2f}", r.n_slots,
                        f"{r.mean_use:.3f}", pattern.slots(scs))) + "\n")
                    csv_f.flush()
            if tot_w:
                part = f"{tot_w:.0f} of {car_rb} PRB" if tot_w < car_rb else "whole carrier"
                print(f"   downlink PRB use {tot_u / tot_w * 100:.0f}% ({part})", flush=True)
            if src is None:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if csv_f:
            csv_f.close()
    if a.json:
        seen = use_n > 0
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"pci": cell.n_id, "scs_khz": scs // 1000, "carrier_low_mhz": car_lo / 1e6,
                       "n_rb": car_rb, "rounds": n_round,
                       "prb_use": [round(float(u), 3) if s_ else None for u, s_ in
                                   zip(np.where(seen, use_acc / np.maximum(use_n, 1), 0), seen)]},
                      f, indent=1)
        log(f"saved {a.json}")
    log(f"done in {time.time() - t0:.1f} s")
    return 0


def cmd_synth(a):
    from .dsp import resample
    from .params import CellConfig
    from .sdr import write_iq
    from .synth import EnbSimulator, SynthConfig, channel
    cell = CellConfig(n_id=a.pci, n_rb=a.nrb, n_ports=a.ports, cp_ext=a.ext_cp, tdd=a.tdd,
                      phich_ng=1)
    sim = EnbSimulator(SynthConfig(cell, sfn0=a.sfn, use_1c=a.dci1c))
    n_frames = int(np.ceil(a.duration / 0.01))
    tx = sim.generate(n_frames)
    y = channel(tx, cell.fs, snr_db=a.snr, cfo=a.cfo, delay=int(a.delay * cell.fs),
                taps=a.taps, seed=a.seed)
    fs = a.rate or cell.fs
    if fs != cell.fs:
        y = resample(y, cell.fs, fs)
    y = y / (4 * np.sqrt(np.mean(np.abs(y) ** 2)))          # ~ -12 dBFS
    fc = parse_freq(a.freq)
    write_iq(a.out, y, fs, fc, extra={"synthetic": True, "pci": a.pci, "n_rb": a.nrb})
    log(f"saved {a.out}: PCI {a.pci}, {a.nrb} RB, {a.ports} port(s), {len(y)} samples @ "
        f"{fs / 1e6:.2f} Msps")


# ------------------------------------------------------------------ main
def build_parser():
    p = argparse.ArgumentParser(prog="ltescan",
                                description="GSM, LTE and 5G NR scanner and analyzer "
                                            "for HackRF and USRP B210")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("bands", help="list supported bands")
    s.set_defaults(func=cmd_bands)

    s = sub.add_parser("earfcn", help="convert EARFCN <-> frequency")
    s.add_argument("values", nargs="+")
    s.set_defaults(func=cmd_earfcn)

    s = sub.add_parser("record", help="record IQ from the receiver to a file")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--freq")
    g.add_argument("--earfcn", type=int)
    s.add_argument("--rate", type=float, default=15.36e6)
    s.add_argument("--duration", type=float, default=0.1)
    s.add_argument("--bw", type=float, help="receiver baseband filter [Hz]")
    s.add_argument("--out", required=True)
    add_sdr_args(s)
    s.set_defaults(func=cmd_record)

    s = sub.add_parser("pps", help="receiver clock error from the USRP's PPS input "
                                   "(time_source=external)")
    s.add_argument("--duration", type=float, default=60.0, help="seconds to run (default 60)")
    s.add_argument("--window", type=float, default=60.0,
                   help="fit the clock error over the last WINDOW s of edges (default 60)")
    s.add_argument("--rate", type=float, default=None,
                   help="sample rate to set first (the master clock follows it)")
    add_sdr_args(s)
    s.set_defaults(func=cmd_pps)

    s = sub.add_parser("scan", help="scan bands / frequencies for cells")
    s.add_argument("--band", type=int, action="append", help="band number (repeatable)")
    s.add_argument("--earfcn", type=int, action="append")
    s.add_argument("--freq", action="append")
    s.add_argument("--rate", type=float, default=20e6, help="sample rate for band scans")
    s.add_argument("--dwell", type=float, default=0.045, help="capture time per step [s]")
    s.add_argument("--duration", type=float, default=None, help="(file) how many seconds to use")
    s.add_argument("--exhaustive", action="store_true", help="test every 100 kHz raster point")
    s.add_argument("--thresh", type=float, default=8.0, help="spectrum occupancy threshold [dB]")
    s.add_argument("--cfo-max", type=float, default=None,
                   help="CFO search range [Hz] (default: 20 ppm of the frequency)")
    s.add_argument("--ppm-hint", type=float, default=None, help="known clock error in ppm (narrows the CFO search)")
    s.add_argument("--sib", action="store_true", help="also decode SIB1 (slower)")
    s.add_argument("--all", action="store_true",
                   help="also show PSS/SSS detections without a decoded MIB (may be ghosts)")
    s.add_argument("--verbose", "-v", action="store_true")
    s.add_argument("--json")
    s.add_argument("--plot", help="save the spectrum to a PNG file")
    add_sdr_args(s)
    add_file_args(s)
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("cell", help="detailed cell analysis (MIB, PCFICH, PDCCH, SIB1)")
    s.add_argument("--freq")
    s.add_argument("--earfcn", type=int)
    s.add_argument("--rate", type=float, default=None, help="sample rate (default 15.36 Msps)")
    s.add_argument("--duration", type=float, default=0.2)
    s.add_argument("--pci", type=int, help="analyze only this cell")
    s.add_argument("--max-cells", type=int, default=3)
    s.add_argument("--max-subframes", type=int, default=None)
    s.add_argument("--no-sib", action="store_true", help="synchronization + MIB only")
    s.add_argument("--rnti", action="store_true", help="discover active C-RNTIs in the PDCCH")
    s.add_argument("--all", action="store_true",
                   help="full reports also for weaker cells whose MIB could not be decoded")
    s.add_argument("--dci", type=int, default=0, metavar="N", help="show the first N DCIs")
    s.add_argument("--cfo-max", type=float, default=None,
                   help="CFO search range [Hz] (default: 20 ppm of the frequency)")
    s.add_argument("--json")
    s.add_argument("--plot", metavar="DIR", help="save diagnostic plots")
    add_export_args(s)
    add_sdr_args(s)
    add_file_args(s)
    s.set_defaults(func=cmd_cell)

    s = sub.add_parser("monitor", help="continuously capture and decode one carrier, "
                                       "streaming PDUs to Wireshark")
    s.add_argument("--freq")
    s.add_argument("--earfcn", type=int)
    s.add_argument("--rate", type=float, default=None, help="sample rate (default 15.36 Msps)")
    s.add_argument("--burst", type=float, default=0.2, help="length of each capture [s]")
    s.add_argument("--count", type=int, default=0, help="number of bursts (0 = until Ctrl+C)")
    s.add_argument("--pci", type=int, help="follow this cell (default: strongest)")
    s.add_argument("--rnti", action="store_true",
                   help="discover active C-RNTIs (DCI 0/1A/1/2/2A) and the PRB use they schedule")
    s.add_argument("--csv", metavar="FILE",
                   help="append one line per burst (load, RNTIs, RAR, paging) to a CSV file")
    s.add_argument("--cfo-max", type=float, default=None,
                   help="CFO search range [Hz] (default: 20 ppm of the frequency)")
    add_export_args(s)
    add_sdr_args(s)
    add_file_args(s)
    s.set_defaults(func=cmd_monitor)

    s = sub.add_parser("nr", help="5G NR: find SS/PBCH blocks, decode the MIB (and SIB1)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--freq", help="capture centre frequency (all GSCNs inside are searched)")
    g.add_argument("--gscn", type=int, help="one synchronization raster entry")
    g.add_argument("--arfcn", type=int, help="SSB NR-ARFCN (absoluteFrequencySSB)")
    g.add_argument("--band", help="scan a whole NR band, e.g. n78")
    s.add_argument("--scs", type=int, choices=[15, 30],
                   help="SSB subcarrier spacing [kHz] (default: from the band)")
    s.add_argument("--rate", type=float, default=20e6, help="sample rate (default 20 Msps)")
    s.add_argument("--duration", type=float, default=None,
                   help="capture length [s] (default 0.045 = two 20 ms SSB periods; with "
                        "--file the whole file). Weak cells: 0.2-0.4 (soft combining)")
    s.add_argument("--cfo-max", type=float, default=None,
                   help="CFO search range [Hz] (default: 20 ppm of the frequency)")
    s.add_argument("--all", action="store_true",
                   help="also show SSB detections whose PBCH did not decode")
    s.add_argument("--json", help="save results to JSON")
    s.add_argument("--sib1", action="store_true",
                   help="also decode SIB1 (PDCCH on CORESET#0 + PDSCH). Live: one more capture "
                        "per cell, centred on its CORESET#0")
    s.add_argument("--sib1-duration", type=float, default=0.2,
                   help="length of the SIB1 capture [s] (default 0.2; repetitions are "
                        "soft-combined, longer helps weak cells)")
    s.add_argument("--si", action="store_true",
                   help="also decode the SI messages scheduled by SIB1 (implies --sib1). Live: "
                        "one more capture long enough for the longest SI period")
    s.add_argument("--si-max-duration", type=float, default=1.0,
                   help="longest capture for SI messages [s] (default 1.0)")
    s.add_argument("--pcap", metavar="FILE",
                   help="write the MIBs, SIB1s and SI messages to a pcap file for Wireshark "
                        "(NR RRC)")
    add_sdr_args(s)
    add_file_args(s)
    s.set_defaults(func=cmd_nr)

    s = sub.add_parser("nrload", help="5G NR: downlink PRB occupancy of a cell's carrier "
                                      "(energy, TDD aware)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--freq", help="capture centre frequency")
    g.add_argument("--gscn", type=int, help="the cell's synchronization raster entry")
    g.add_argument("--arfcn", type=int, help="SSB NR-ARFCN")
    s.add_argument("--pci", type=int, help="this cell (default: strongest)")
    s.add_argument("--scs", type=int, choices=[15, 30], help="SSB subcarrier spacing [kHz]")
    s.add_argument("--rate", type=float, default=20e6, help="sample rate (default 20 Msps)")
    s.add_argument("--burst", type=float, default=0.2, help="capture length per band [s]")
    s.add_argument("--count", type=int, default=1, help="rounds (0 = until Ctrl+C)")
    s.add_argument("--sweep", action="store_true",
                   help="also measure the whole carrier piece by piece (from SIB1)")
    s.add_argument("--duration", type=float, default=None, help="(file) seconds to use")
    s.add_argument("--cfo-max", type=float, default=None, help="CFO search range [Hz]")
    s.add_argument("--band", help=argparse.SUPPRESS)
    s.add_argument("--csv", metavar="FILE", help="append one line per band and round")
    s.add_argument("--json", metavar="FILE", help="save the mean use of every PRB")
    add_sdr_args(s)
    add_file_args(s)
    s.set_defaults(func=cmd_nrload)

    s = sub.add_parser("gsm", help="GSM: find cells, decode BSIC and System Information "
                                   "(operator, LAC, cell id, neighbours)")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--band", action="append", choices=["850", "900", "gsmr", "1800"],
                   help="scan a whole band (repeatable); 900 is E-GSM, gsmr the railway band")
    g.add_argument("--arfcn", type=int, action="append", help="only this ARFCN (repeatable)")
    s.add_argument("--freq", help="capture centre frequency (every ARFCN inside is searched)")
    s.add_argument("--rate", type=float, default=None,
                   help="sample rate (default 20 Msps, 4 Msps for a single --arfcn)")
    s.add_argument("--duration", type=float, default=None,
                   help="capture length [s] (default 2.0: every System Information message "
                        "comes at least once in 1.9 s; with --file the whole file)")
    s.add_argument("--cfo-max", type=float, default=None,
                   help="CFO search range [Hz] (default: 20 ppm of the frequency)")
    s.add_argument("--all", action="store_true",
                   help="also show detections with a single SCH and no BCCH (may be false)")
    s.add_argument("--verbose", "-v", action="store_true", help="full report of every cell")
    s.add_argument("--json", help="save results to JSON")
    s.add_argument("--pcap", metavar="FILE",
                   help="write the BCCH blocks to a pcap file ('-' = stdout) in GSMTAP framing")
    s.add_argument("--udp", nargs="?", const="127.0.0.1:4729", metavar="HOST:PORT",
                   help="send the BCCH blocks as GSMTAP over UDP (default 127.0.0.1:4729)")
    add_sdr_args(s)
    add_file_args(s)
    s.set_defaults(func=cmd_gsm)

    s = sub.add_parser("gsm-monitor", help="GSM: receive one cell without gaps: System "
                                           "Information, paging and channel assignments")
    s.add_argument("--arfcn", type=int, required=True, help="BCCH carrier (see ltescan gsm)")
    s.add_argument("--bsic", metavar="NB", help="only the cell with this BSIC, e.g. 25")
    s.add_argument("--duration", type=float, default=0, help="seconds (0 = until Ctrl+C)")
    s.add_argument("--interval", type=float, default=2.0, help="seconds per status line")
    s.add_argument("--rate", type=float, default=None, help="sample rate (default 4 Msps)")
    s.add_argument("--cfo-max", type=float, default=None,
                   help="CFO search range [Hz] (default: 20 ppm of the frequency)")
    s.add_argument("--idle", action="store_true",
                   help="also export empty paging and fill blocks")
    s.add_argument("--csv", metavar="FILE", help="append one line per interval to a CSV file")
    s.add_argument("--pcap", metavar="FILE",
                   help="write the messages to a pcap file ('-' = stdout) in GSMTAP framing")
    s.add_argument("--udp", nargs="?", const="127.0.0.1:4729", metavar="HOST:PORT",
                   help="send the messages as GSMTAP over UDP (default 127.0.0.1:4729)")
    add_sdr_args(s)
    add_file_args(s)
    s.set_defaults(func=cmd_gsm_monitor)

    s = sub.add_parser("synth", help="generate a synthetic LTE signal for testing")
    s.add_argument("--out", required=True)
    s.add_argument("--pci", type=int, default=123)
    s.add_argument("--nrb", type=int, default=25, choices=[6, 15, 25, 50, 75, 100])
    s.add_argument("--ports", type=int, default=2, choices=[1, 2, 4])
    s.add_argument("--ext-cp", action="store_true")
    s.add_argument("--tdd", action="store_true")
    s.add_argument("--dci1c", action="store_true", help="schedule SIB1 with DCI 1C")
    s.add_argument("--sfn", type=int, default=0)
    s.add_argument("--duration", type=float, default=0.1)
    s.add_argument("--snr", type=float, default=15.0)
    s.add_argument("--cfo", type=float, default=5e3)
    s.add_argument("--delay", type=float, default=0.0021, help="initial delay [s]")
    s.add_argument("--taps", type=int, default=1, help="number of channel taps")
    s.add_argument("--rate", type=float, default=None, help="resample to this rate")
    s.add_argument("--freq", default="1842.5M", help="frequency stored in the metadata")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synth)
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    a = build_parser().parse_args(argv)
    if getattr(a, "pcap", None) == "-":
        sys.stdout = sys.stderr          # stdout carries the binary pcap stream
    try:
        return a.func(a) or 0
    except RuntimeError as e:
        log(f"error: {e}")
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

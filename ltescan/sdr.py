"""IQ sources: HackRF (hackrf_transfer or SoapySDR), USRP B200/B210 (SoapyUHD) and IQ files."""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOWS = os.name == "nt"

# HackRF MAX2837 baseband filter bandwidths (Hz)
HACKRF_BB_FILTERS = [1.75e6, 2.5e6, 3.5e6, 5e6, 5.5e6, 6e6, 7e6, 8e6, 9e6, 10e6, 12e6,
                     14e6, 15e6, 20e6, 24e6, 28e6]


def pick_bb_filter(bw: float) -> float:
    for f in HACKRF_BB_FILTERS:
        if f >= bw:
            return f
    return HACKRF_BB_FILTERS[-1]


def _hackrf_candidates() -> list[Path]:
    """Usual install locations of hackrf_transfer that are often not on PATH."""
    env = os.environ
    dirs = []
    if os.name == "nt":
        for pf in {env.get("ProgramFiles"), env.get("ProgramFiles(x86)"),
                   env.get("ProgramW6432"), r"C:\Program Files"}:
            if pf:
                dirs += [Path(pf) / "PothosSDR" / "bin", Path(pf) / "HackRF" / "bin",
                         Path(pf) / "hackrf" / "bin"]
        home = Path.home()
        for base in ("radioconda", "miniforge3", "mambaforge", "miniconda3", "anaconda3"):
            dirs.append(home / base / "Library" / "bin")
        if env.get("CONDA_PREFIX"):
            dirs.append(Path(env["CONDA_PREFIX"]) / "Library" / "bin")
        names = ["hackrf_transfer.exe"]
    else:
        dirs += [Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path("/usr/bin"),
                 Path("/opt/local/bin")]
        if env.get("CONDA_PREFIX"):
            dirs.append(Path(env["CONDA_PREFIX"]) / "bin")
        names = ["hackrf_transfer"]
    return [d / n for d in dirs for n in names]


def find_hackrf_transfer() -> str | None:
    """$HACKRF_TRANSFER, then PATH, then the usual install locations."""
    p = os.environ.get("HACKRF_TRANSFER")
    if p:
        if Path(p).is_file():
            return p
        raise RuntimeError(f"HACKRF_TRANSFER={p} does not exist")
    p = shutil.which("hackrf_transfer")
    if p:
        return p
    return next((str(c) for c in _hackrf_candidates() if c.is_file()), None)


HACKRF_NOT_FOUND = (
    "'hackrf_transfer' not found (looked in PATH and the usual PothosSDR/radioconda/"
    "Homebrew locations). Install the HackRF host tools, add their directory to PATH, "
    "or point to the program with --hackrf-transfer PATH or the HACKRF_TRANSFER "
    "environment variable.")


@dataclass
class Capture:
    x: np.ndarray       # complex64 samples
    fs: float           # nominal sample rate
    fc: float           # nominal centre frequency


class IqSource:
    """Base class. `ppm` is the known clock error of the receiver: the
    source tunes so that the *real* frequency/rate equal the requested.

    `agc_gain` is the gain stage the monitors' clipping AGC may lower (and
    raise again up to `agc_max`), `agc_name` its name in log messages, and
    `agc_step` the step it is lowered by; None when the source has none.

    `pps` is a PpsClock when the clock error comes from a PPS input
    (start_pps), and `log` a function for messages about it."""
    ppm: float = 0.0
    pps = None
    log = None
    agc_name = "RX"
    agc_step = 6
    agc_max: float | None = None
    max_rate = 20e6

    @property
    def agc_gain(self):
        return None

    def capture(self, fc: float, fs: float, n: int, bb_filter: float | None = None) -> Capture:
        raise NotImplementedError

    def stream(self, fc: float, fs: float, n: int, bb_filter: float | None = None):
        """Pieces of n samples without end; None marks a gap (lost samples)
        before the next piece. This fallback repeats capture(), with a gap
        after every piece; the receivers below stream without gaps."""
        n = max(n, int(2.0 * fs))
        while True:
            yield self.capture(fc, fs, n, bb_filter).x
            yield None

    def describe(self) -> str:
        return type(self).__name__

    def start_pps(self, seconds: float = 10.0):
        raise RuntimeError("this receiver has no PPS (external time) input; "
                           "PPS clock correction needs a USRP")

    def _corr(self, v: float) -> float:
        return v / (1 + self.ppm * 1e-6)


class HackRfTransfer(IqSource):
    """Uses the `hackrf_transfer` command line tool (part of hackrf host
    tools; on Windows e.g. from PothosSDR or the official release zip)."""

    def __init__(self, lna: int = 32, vga: int = 30, amp: bool = False, serial: str | None = None,
                 ppm: float = 0.0, exe: str | list | None = None, settle_ms: float = 20.0):
        if isinstance(exe, str) and not (Path(exe).is_file() or shutil.which(exe)):
            raise RuntimeError(f"hackrf_transfer program {exe} does not exist")
        exe = exe or find_hackrf_transfer()
        # exe may also be a command prefix list (e.g. [python, script])
        self.exe = list(exe) if isinstance(exe, (list, tuple)) else ([exe] if exe else None)
        if not self.exe:
            raise RuntimeError(HACKRF_NOT_FOUND)
        self.lna = int(lna) // 8 * 8
        self.vga = int(vga) // 2 * 2
        self.amp = amp
        self.serial = serial
        self.ppm = ppm
        self.settle_ms = settle_ms

    agc_name = "VGA"

    @property
    def agc_gain(self):
        return self.vga

    @agc_gain.setter
    def agc_gain(self, v):
        self.vga = int(v) // 2 * 2

    def describe(self):
        return f"HackRF (hackrf_transfer), LNA {self.lna} dB, VGA {self.vga} dB" + \
            (", amp on" if self.amp else "")

    def _command(self, path, fc, fs, bb_filter) -> list[str]:
        cmd = [*self.exe, "-r", path, "-f", str(int(round(self._corr(fc)))),
               "-s", str(int(round(self._corr(fs)))),
               "-l", str(self.lna), "-g", str(self.vga), "-a", "1" if self.amp else "0"]
        if bb_filter:
            cmd += ["-b", str(int(pick_bb_filter(bb_filter)))]
        if self.serial:
            cmd += ["-d", self.serial]
        return cmd

    def capture(self, fc, fs, n, bb_filter=None) -> Capture:
        skip = int(self.settle_ms * 1e-3 * fs)
        total = n + skip
        fd, path = tempfile.mkstemp(suffix=".cs8")
        os.close(fd)
        try:
            cmd = self._command(path, fc, fs, bb_filter) + ["-n", str(total)]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30 + n / fs * 4)
            raw = np.fromfile(path, dtype=np.int8)
            if raw.size < 2 * total:
                raise RuntimeError(f"hackrf_transfer returned {raw.size // 2} of {total} samples:\n"
                                   + (res.stderr or res.stdout)[-800:])
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        x = cs8_to_complex(raw[2 * skip:2 * total])
        return Capture(x, fs, fc)

    def stream(self, fc, fs, n, bb_filter=None):
        if os.name == "nt":
            # hackrf_transfer leaves stdout in text mode there, which corrupts
            # the samples: repeated captures instead
            yield from super().stream(fc, fs, n, bb_filter)
            return
        with tempfile.TemporaryFile() as err:
            p = subprocess.Popen(self._command("-", fc, fs, bb_filter), stdout=subprocess.PIPE,
                                 stderr=err)
            try:
                p.stdout.read(2 * int(self.settle_ms * 1e-3 * fs))
                while True:
                    raw = p.stdout.read(2 * n)
                    if len(raw) < 2 * n:
                        p.wait(5)
                        err.seek(0)
                        raise RuntimeError("hackrf_transfer stopped:\n"
                                           + err.read().decode(errors="replace")[-800:])
                    yield cs8_to_complex(np.frombuffer(raw, np.int8))
            finally:
                p.terminate()
                p.stdout.close()
                p.wait(5)


class PpsClock:
    """Receiver clock error from a 1PPS input (USRP time_source=external,
    e.g. the PPS output of a GPS module that is not a GPSDO).

    The device time counts master-clock ticks, and the master clock and the
    LO share one reference oscillator, so the device time latched at the PPS
    edges advances by (1 + ppm·1e-6) s per real second. The edges need not be
    read every second: the whole number of seconds between two readings
    follows by rounding, so the stream can run in between. The estimate is a
    straight-line fit over the edges of the last `window` seconds.

    `read()` returns the device time of the last PPS edge in ns. A change of
    the master clock (sample rate) makes the device time jump and leaves a
    stale latched value: call reset() after one."""

    MAX_PPM = 100.0               # an interval further from whole seconds: a jump

    def __init__(self, read, window: float = 60.0, clock=None, sleep=None):
        self.read, self.window = read, window
        self.clock, self.sleep = clock or time.monotonic, sleep or time.sleep
        self.last_edge = None     # host time when a new edge was last seen
        self.reset()

    def reset(self):
        self.stale = self.read()
        self.edges = []           # (whole seconds since the first edge, device ns)

    def poll(self) -> bool:
        """Read the latched time; True when a new edge was seen."""
        p = self.read()
        if p == self.stale or (self.edges and p == self.edges[-1][1]):
            return False
        self.stale = None
        self.last_edge = self.clock()
        if self.edges:
            k0, p0 = self.edges[-1]
            d = p - p0
            k = round(d / 1e9)
            if k < 1 or abs(d - k * 1e9) > k * 1e3 * self.MAX_PPM:
                self.edges = []   # device time jumped (or a glitch): start again
            else:
                self.edges.append((k0 + k, p))
                while len(self.edges) > 2 and self.edges[-1][0] - self.edges[1][0] >= self.window:
                    self.edges.pop(0)
                return True
        self.edges.append((0, p))
        return True

    def span(self) -> int:
        """Seconds covered by the edges in hand."""
        return self.edges[-1][0] - self.edges[0][0] if self.edges else 0

    def estimate(self, min_span: float = 10.0) -> float | None:
        """Clock error in ppm, or None with fewer than min_span seconds."""
        if len(self.edges) < 2 or self.span() < min_span:
            return None
        k = np.array([e[0] for e in self.edges], float)
        p = np.array([e[1] - self.edges[0][1] for e in self.edges], float)
        slope = np.polyfit(k, p, 1)[0]                   # ns per second
        return (slope - 1e9) / 1e3

    def lost(self, after: float = 3.0) -> bool:
        return self.last_edge is not None and self.clock() - self.last_edge > after

    def measure(self, seconds: float = 10.0, timeout: float = 3.0) -> float:
        """Block until `seconds` of edges give an estimate."""
        self.reset()
        t0 = self.clock()
        while True:
            self.poll()
            est = self.estimate(seconds)
            if est is not None:
                return est
            waited = self.clock() - t0
            if self.last_edge is None and waited > timeout:
                raise RuntimeError(f"no PPS edges in {timeout:g} s on the external time input "
                                   "(is the GPS receiving? its PPS output usually starts "
                                   "only with a position fix)")
            if waited > seconds + 3 * timeout:
                raise RuntimeError("PPS edges are not one second apart: not a PPS signal?")
            self.sleep(0.05)


# Where the PPS may be: 'external' is the PPS connector of a B2x0. Some FPGA images for B210
# clones put the on-board GPS module's PPS on 'gpsdo' only, others merge both into either.
PPS_SOURCES = ("external", "gpsdo")


def select_pps(dev, timeout: float = 3.5) -> str:
    """Set the first time source that has regular 1 s edges; returns its name."""
    names = [n for n in PPS_SOURCES if n in dev.time_sources()]
    if not names:
        raise RuntimeError(f"{dev.hardware or dev.driver} has no external time (PPS) input")
    for name in names:
        dev.set_time_source(name)
        clk = PpsClock(lambda: dev.hardware_time("PPS"))
        t0 = clk.clock()
        while clk.clock() - t0 < timeout:
            clk.poll()
            if clk.estimate(1) is not None:
                return name
            clk.sleep(0.05)
    raise RuntimeError(f"no PPS edges on time source {' or '.join(names)} (is the GPS receiving? "
                       "its PPS output usually starts only with a position fix)")


class SoapySource(IqSource):
    """Any SoapySDR device through the SoapySDR C library (ctypes, so no
    Python bindings are needed): a HackRF (SoapyHackRF, LNA/VGA/AMP gains),
    a USRP B200/B210 (SoapyUHD) or anything else with one overall gain."""

    def __init__(self, args: str = "driver=hackrf", lna: int = 32, vga: int = 30,
                 amp: bool = False, gain: float | None = None, antenna: str | None = None,
                 channel: int = 0, serial: str | None = None, ppm: float = 0.0,
                 settle_ms: float = 20.0):
        from . import soapy
        if serial:
            args += f",serial={serial}"
        raw_io = "driver=uhd" in args and soapy.uhd_raw_io()
        if raw_io or ("driver=uhd" in args and WINDOWS):
            args += "".join(f",{k}={v}" for k, v in self.BIG_FRAME_ARGS.items() if k not in args)
        # Windows without RAW_IO: 16 bits only in big frames, with packets of one USB read
        self.one_read = not raw_io and WINDOWS and "recv_frame_size=16360" in args
        self.sc16_only = raw_io or self.one_read
        self.args = args
        self.dev = soapy.Device(args, channel)
        self.ppm = ppm
        self.settle_ms = settle_ms
        self._last = {}
        self.hackrf = self.dev.driver.lower() == "hackrf"
        if self.hackrf:
            self.lna, self.vga, self.amp = int(lna) // 8 * 8, int(vga) // 2 * 2, amp
            self.dev.set_gain(self.lna, "LNA")
            self.dev.set_gain(self.vga, "VGA")
            self.dev.set_gain(14 if amp else 0, "AMP")
            self.agc_name, self.agc_step = "VGA", 6
        else:
            lo, hi = self.dev.gain_range()
            self.gain_lo, self.gain_hi = lo, hi
            self._gain = float(np.clip(gain if gain is not None else lo + 0.7 * (hi - lo), lo, hi))
            self.dev.set_gain(self._gain)
            self.agc_name, self.agc_step = "RX", 6
        self.uhd = self.dev.driver.lower() in ("b200", "uhd")
        if self.uhd:
            # 16-bit samples over USB reach ~20 Msps, 8-bit (WIRE=sc8) 40 Msps;
            # with RAW_IO 16-bit samples reach the AD9361's full bandwidth. Without it 56 Msps
            # overflows now and then, and UHD 4.0 (PothosSDR) may not start again after that
            self.max_rate = 56e6 if raw_io else self.SC8_ABOVE * 2
        if antenna:
            self.dev.set_antenna(antenna)

    @property
    def agc_gain(self):
        return self.vga if self.hackrf else self._gain

    @agc_gain.setter
    def agc_gain(self, v):
        if self.hackrf:
            self.vga = int(v) // 2 * 2
            self.dev.set_gain(self.vga, "VGA")
        else:
            self._gain = float(np.clip(v, self.gain_lo, self.gain_hi))
            self.dev.set_gain(self._gain)

    @property
    def gain(self):
        return None if self.hackrf else self._gain

    def describe(self):
        d = self.dev
        name = d.hardware or d.driver
        if self.hackrf:
            return f"{name} (SoapySDR), LNA {self.lna} dB, VGA {self.vga} dB"
        return f"{name} (SoapySDR {d.driver}), gain {self._gain:.0f} dB " \
               f"(range {self.gain_lo:.0f}-{self.gain_hi:.0f}), up to {self.max_rate / 1e6:g} Msps"

    def start_pps(self, seconds: float = 10.0):
        """Measure the clock error from the 1PPS input (see PPS_SOURCES)
        for `seconds`, then keep it up to date between captures."""
        d = self.dev
        name = select_pps(d)
        self.pps = PpsClock(lambda: d.hardware_time("PPS"))
        self.ppm = self.pps.measure(seconds)
        self.pps_seconds = seconds
        self._pps_lost = False
        if self.log:
            self.log(f"PPS: clock error {self.ppm:+.3f} ppm ({seconds:g} s of edges, "
                     f"time source {name})")
        return self.ppm

    PPS_UPDATE = 0.01         # ppm: smaller changes are not worth a retune

    def _track_pps(self):
        p = self.pps
        p.poll()
        if p.lost():
            if not self._pps_lost and self.log:
                self.log(f"PPS: no edges for {p.clock() - p.last_edge:.0f} s, "
                         f"keeping {self.ppm:+.3f} ppm")
            self._pps_lost = True
            return
        if self._pps_lost and self.log:
            self.log("PPS: edges again")
        self._pps_lost = False
        est = p.estimate(self.pps_seconds)
        if est is not None and abs(est - self.ppm) >= self.PPS_UPDATE:
            if self.log and abs(est - self.ppm) >= 0.05:
                self.log(f"PPS: clock error {self.ppm:+.3f} -> {est:+.3f} ppm")
            self.ppm = est

    def _set(self, key, value, fn):
        if self._last.get(key) != value:      # retuning a USRP's clock is slow
            fn(value)
            self._last[key] = value

    SC8_ABOVE = 20e6          # USRP B2xx: 8-bit wire format above this rate (unless sc16_only)
    BIG_FRAME_ARGS = {"recv_frame_size": 16360, "num_recv_frames": 512}
    # WinUSB without RAW_IO does ~20000 reads/s, and a packet that fills the 16360-byte
    # frame costs two; 3834 samples (15352 bytes) end within the first 15360 bytes: one
    ONE_READ_ARGS = {"spp": 3834}

    def _tune(self, fc, fs, bb_filter):
        d = self.dev
        if self.uhd:
            stream_args = {}
            if fs > self.SC8_ABOVE + 1:
                stream_args = (self.ONE_READ_ARGS if self.one_read else
                               {} if self.sc16_only else {"WIRE": "sc8"})
            d.set_stream_args(stream_args)
        if self.pps:
            self._track_pps()
        rate = self._corr(fs)
        if self._last.get("rate") != rate:
            self._set("rate", rate, d.set_rate)
            if self.pps:
                # a new master clock rate: the device time jumps
                self.pps.reset()
        if bb_filter:
            bw = pick_bb_filter(bb_filter) if self.hackrf else min(max(bb_filter, 1.5e6), 56e6)
            self._set("bw", bw, d.set_bandwidth)
        self._set("freq", self._corr(fc), d.set_freq)

    def capture(self, fc, fs, n, bb_filter=None) -> Capture:
        d = self.dev
        self._tune(fc, fs, bb_filter)
        skip = int(self.settle_ms * 1e-3 * fs)
        err = None
        for _ in range(4):
            x, err = d.read(n + skip)
            if err is None:
                return Capture(x[skip:], fs, fc)
        raise RuntimeError(f"{self.describe()}: stream error {err} in 4 attempts "
                           f"({fs / 1e6:.2f} Msps; an overflow means the USB link or the host "
                           f"is too slow for this rate)")

    def stream(self, fc, fs, n, bb_filter=None):
        self._tune(fc, fs, bb_filter)
        skip = int(self.settle_ms * 1e-3 * fs)
        for x, err in self.dev.receive(n):
            if err is not None:
                yield None
                continue
            if skip:
                x, skip = x[skip:], max(0, skip - len(x))
            if len(x):
                yield x

    def close(self):
        self.dev.close()


def threaded(pieces, depth: int = 64):
    """Runs a stream() in its own thread, so that decoding never holds up the
    receiver. When the consumer falls `depth` pieces behind, pieces are
    dropped and a gap (None) is reported."""
    q, stop = queue.Queue(depth), threading.Event()
    end = object()

    def put(v):
        while not stop.is_set():
            try:
                return q.put(v, timeout=0.2)
            except queue.Full:
                pass

    def run():
        lost, last = False, end
        try:
            for x in pieces:
                if stop.is_set():
                    break
                if q.qsize() >= depth - 2:
                    lost = True
                    continue
                if lost:
                    put(None)
                    lost = False
                put(x)
        except Exception as e:                       # handed over to the consumer
            last = e
        finally:
            pieces.close()
            put(last)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        while True:
            x = q.get()
            if x is end:
                return
            if isinstance(x, Exception):
                raise x
            yield x
    finally:
        stop.set()
        th.join(10)


def uhd_images_dir() -> str | None:
    """$UHD_IMAGES_DIR, or the first usual location that holds B2xx images
    (so the user does not have to set the variable)."""
    if os.environ.get("UHD_IMAGES_DIR"):
        return os.environ["UHD_IMAGES_DIR"]
    return next((str(c) for c in _uhd_image_dirs() if (c / "usrp_b200_fw.hex").is_file()), None)


def _uhd_image_dirs() -> list[Path]:
    """Where UHD installers and image downloads usually put the images."""
    cands = []
    if os.name == "nt":
        env = os.environ
        for pf in {env.get("ProgramFiles"), env.get("ProgramW6432"), r"C:\Program Files"}:
            if pf:
                cands += [Path(pf) / "PothosSDR" / "share" / "uhd" / "images",
                          Path(pf) / "UHD" / "share" / "uhd" / "images"]
        if env.get("LOCALAPPDATA"):
            cands.append(Path(env["LOCALAPPDATA"]) / "uhd" / "images")
    else:
        cands += [Path("/usr/share/uhd/images"), Path("/usr/local/share/uhd/images"),
                  Path("/opt/homebrew/share/uhd/images")]
    cands.append(Path.home() / ".local" / "share" / "uhd" / "images")
    return cands


UHD_IMAGES_MISSING = (
    "the USRP B200/B210 needs the UHD firmware and FPGA images (usrp_b200_fw.hex, "
    "usrp_b210_fpga.bin) and none were found. Download them with "
    "'uhd_images_downloader -t b2xx' (or from files.ettus.com, matching your UHD version) "
    "and either put them in {where} or set UHD_IMAGES_DIR.")


def open_uhd(gain=None, antenna=None, channel=0, serial=None, ppm=0.0, args=None, **_):
    """A USRP B200/B210 (or a clone) through SoapySDR's UHD module."""
    images = uhd_images_dir()
    if images:
        os.environ["UHD_IMAGES_DIR"] = images
    else:
        where = (r"%LOCALAPPDATA%\uhd\images" if os.name == "nt"
                 else "~/.local/share/uhd/images")
        raise RuntimeError(UHD_IMAGES_MISSING.format(where=where))
    os.environ.setdefault("UHD_LOG_CONSOLE_LEVEL", "warning")
    return SoapySource(args or "driver=uhd,type=b200", gain=gain,
                       antenna=antenna or "RX2", channel=channel, serial=serial, ppm=ppm)


def detect_devices() -> list[str]:
    """Kinds of receivers attached ('hackrf', 'uhd'), found with SoapySDR's
    enumeration; empty when SoapySDR is not installed."""
    try:
        from . import soapy
        found = []
        if soapy.enumerate_devices("driver=hackrf"):
            found.append("hackrf")
        os.environ.setdefault("UHD_LOG_CONSOLE_LEVEL", "error")
        images = uhd_images_dir()                 # UHD cannot even list a B2xx without them
        if images:
            os.environ["UHD_IMAGES_DIR"] = images
        if soapy.enumerate_devices("driver=uhd,type=b200"):
            found.append("uhd")
        return found
    except (RuntimeError, OSError):
        return []


def open_sdr(driver: str = "auto", exe: str | None = None, gain=None, antenna=None,
             channel=0, device_args=None, **kw) -> IqSource:
    """driver: auto (an attached HackRF, else an attached USRP B2xx),
    hackrf_transfer, soapy (HackRF through SoapySDR, or any --device-args),
    uhd (USRP B200/B210)."""
    if driver == "auto" and not exe:
        if device_args:
            driver = "soapy"
        else:
            found = detect_devices()
            if "uhd" in found and "hackrf" not in found:
                driver = "uhd"
    if driver == "uhd":
        return open_uhd(gain=gain, antenna=antenna, channel=channel, args=device_args, **kw)
    if driver in ("auto", "hackrf_transfer"):
        try:
            return HackRfTransfer(exe=exe, **kw)
        except RuntimeError as e:
            if driver != "auto" or exe:
                raise
            why = str(e)
    else:
        why = ""
    try:
        return SoapySource(device_args or "driver=hackrf", gain=gain, antenna=antenna,
                           channel=channel, **kw)
    except (RuntimeError, OSError) as e:
        raise RuntimeError((why + "\n" if why else "") + f"SoapySDR: {e}") from e


# ------------------------------------------------------------------ files
def cs8_to_complex(raw: np.ndarray) -> np.ndarray:
    f = raw.astype(np.float32) / 128.0
    return (f[0::2] + 1j * f[1::2]).astype(np.complex64)


FORMATS = {".cs8": "cs8", ".iq": "cs8", ".bin": "cs8", ".cs16": "cs16", ".sc16": "cs16",
           ".cf32": "cf32", ".fc32": "cf32", ".cfile": "cf32", ".raw": "cf32", ".npy": "npy"}


def meta_path(path: str | Path) -> Path:
    return Path(str(path) + ".json")


def read_iq(path: str | Path, fmt: str | None = None, max_samples: int | None = None,
            offset: int = 0):
    """Returns (samples, metadata dict). Metadata comes from a sidecar
    '<file>.json' (written by `record` / `synth`) if present."""
    path = Path(path)
    fmt = fmt or FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(f"unknown file format {path.suffix}; give --format")
    meta = {}
    mp = meta_path(path)
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    count = -1 if max_samples is None else max_samples
    if fmt == "npy":
        x = np.load(path).astype(np.complex64)[offset:]
        if max_samples:
            x = x[:max_samples]
    elif fmt == "cs8":
        raw = np.fromfile(path, dtype=np.int8, count=2 * count if count > 0 else -1,
                          offset=2 * offset)
        x = cs8_to_complex(raw)
    elif fmt == "cs16":
        raw = np.fromfile(path, dtype=np.int16, count=2 * count if count > 0 else -1,
                          offset=4 * offset).astype(np.float32) / 32768.0
        x = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64)
    else:
        x = np.fromfile(path, dtype=np.complex64, count=count, offset=8 * offset)
    return x, meta


def write_iq(path: str | Path, x: np.ndarray, fs: float, fc: float, fmt: str | None = None,
             extra: dict | None = None):
    path = Path(path)
    fmt = fmt or FORMATS.get(path.suffix.lower(), "cs8")
    if fmt == "cs8":
        peak = max(np.max(np.abs(x.real)), np.max(np.abs(x.imag)), 1e-12)
        scale = 127.0 / peak if peak > 1.0 else 127.0
        iq = np.empty(2 * len(x), dtype=np.int8)
        iq[0::2] = np.clip(np.round(x.real * scale), -127, 127)
        iq[1::2] = np.clip(np.round(x.imag * scale), -127, 127)
        iq.tofile(path)
    elif fmt == "cs16":
        iq = np.empty(2 * len(x), dtype=np.int16)
        iq[0::2] = np.clip(np.round(x.real * 32767), -32767, 32767)
        iq[1::2] = np.clip(np.round(x.imag * 32767), -32767, 32767)
        iq.tofile(path)
    elif fmt == "npy":
        np.save(path, x.astype(np.complex64))
    else:
        x.astype(np.complex64).tofile(path)
    meta = {"sample_rate": fs, "center_freq": fc, "format": fmt}
    meta.update(extra or {})
    meta_path(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")

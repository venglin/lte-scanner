"""Minimal ctypes binding to the SoapySDR C API (libSoapySDR 0.7-0.9).

The SoapySDR Python module is built for one Python version (PothosSDR on
Windows ships it for Python 3.9), but the C library works with any. Only the
receive calls ltescan needs are bound: enumerate, open, rate, frequency,
gain, bandwidth, antenna, time source / hardware time (PPS) and one RX stream.
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
import os
import shutil
from pathlib import Path

import numpy as np

SOAPY_SDR_RX = 1
SOAPY_SDR_END_BURST = 1 << 1
SOAPY_SDR_HAS_TIME = 1 << 2
ERRORS = {-1: "TIMEOUT", -2: "STREAM_ERROR", -3: "CORRUPTION", -4: "OVERFLOW",
          -5: "NOT_SUPPORTED", -6: "TIME_ERROR", -7: "UNDERFLOW"}
TIMEOUT, OVERFLOW = -1, -4


class _Kwargs(C.Structure):
    _fields_ = [("size", C.c_size_t), ("keys", C.POINTER(C.c_char_p)),
                ("vals", C.POINTER(C.c_char_p))]


class _Range(C.Structure):
    _fields_ = [("minimum", C.c_double), ("maximum", C.c_double), ("step", C.c_double)]


def _install_dirs() -> list[Path]:
    """Directories that usually hold the SoapySDR library (PothosSDR,
    radioconda/conda, Homebrew, system)."""
    env = os.environ
    dirs = []
    if env.get("SOAPY_SDR_ROOT"):
        dirs.append(Path(env["SOAPY_SDR_ROOT"]) / ("bin" if os.name == "nt" else "lib"))
    if os.name == "nt":
        for pf in {env.get("ProgramFiles"), env.get("ProgramW6432"), r"C:\Program Files"}:
            if pf:
                dirs.append(Path(pf) / "PothosSDR" / "bin")
        home = Path.home()
        for base in ("radioconda", "miniforge3", "mambaforge", "miniconda3", "anaconda3"):
            dirs.append(home / base / "Library" / "bin")
        if env.get("CONDA_PREFIX"):
            dirs.append(Path(env["CONDA_PREFIX"]) / "Library" / "bin")
    else:
        if env.get("CONDA_PREFIX"):
            dirs.append(Path(env["CONDA_PREFIX"]) / "lib")
        dirs += [Path("/opt/homebrew/lib"), Path("/usr/local/lib"), Path("/usr/lib"),
                 Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib/aarch64-linux-gnu")]
    return dirs


def find_library() -> str | None:
    """$SOAPY_SDR_LIB, the usual install locations, then the system search."""
    p = os.environ.get("SOAPY_SDR_LIB")
    if p:
        return p
    names = (["SoapySDR.dll"] if os.name == "nt" else
             ["libSoapySDR.dylib", "libSoapySDR.so", "libSoapySDR.so.0.8", "libSoapySDR.so.0.7"])
    for d in _install_dirs():
        for n in names:
            if (d / n).is_file():
                return str(d / n)
    exe = shutil.which("SoapySDRUtil")                  # its own directory on Windows
    if exe and os.name == "nt" and (Path(exe).parent / "SoapySDR.dll").is_file():
        return str(Path(exe).parent / "SoapySDR.dll")
    return ctypes.util.find_library("SoapySDR")


_LIB = None


def library():
    """Load and prototype the SoapySDR C library (once)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    path = find_library()
    if not path:
        raise RuntimeError("SoapySDR library not found (install PothosSDR on Windows, "
                           "soapysdr-tools / SoapySDR on Linux or macOS, or set SOAPY_SDR_LIB)")
    if os.name == "nt":
        # dependencies (uhd.dll, boost, libusb) sit next to SoapySDR.dll
        os.add_dll_directory(str(Path(path).parent))
        os.environ["PATH"] = str(Path(path).parent) + os.pathsep + os.environ.get("PATH", "")
    # RTLD_GLOBAL: on macOS SoapySDR's modules (SoapyHackRF, SoapyUHD) look up
    # its symbols in the flat namespace and do not load without it
    lib = C.CDLL(path, mode=C.RTLD_GLOBAL)
    D, S, I, Z, F = C.c_void_p, C.c_char_p, C.c_int, C.c_size_t, C.c_double

    def proto(name, res, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, list(args)

    proto("SoapySDR_getAPIVersion", S)
    proto("SoapySDRDevice_lastError", S)
    proto("SoapySDRDevice_enumerateStrArgs", C.POINTER(_Kwargs), S, C.POINTER(Z))
    proto("SoapySDRKwargsList_clear", None, C.POINTER(_Kwargs), Z)
    proto("SoapySDRDevice_makeStrArgs", D, S)
    proto("SoapySDRDevice_unmake", I, D)
    proto("SoapySDRDevice_getDriverKey", C.c_void_p, D)
    proto("SoapySDRDevice_getHardwareKey", C.c_void_p, D)
    proto("SoapySDRDevice_setSampleRate", I, D, I, Z, F)
    proto("SoapySDRDevice_getSampleRate", F, D, I, Z)
    proto("SoapySDRDevice_setFrequency", I, D, I, Z, F, C.c_void_p)
    proto("SoapySDRDevice_getFrequency", F, D, I, Z)
    proto("SoapySDRDevice_setGain", I, D, I, Z, F)
    proto("SoapySDRDevice_getGain", F, D, I, Z)
    proto("SoapySDRDevice_setGainElement", I, D, I, Z, S, F)
    proto("SoapySDRDevice_getGainRange", _Range, D, I, Z)
    proto("SoapySDRDevice_setBandwidth", I, D, I, Z, F)
    proto("SoapySDRDevice_setAntenna", I, D, I, Z, S)
    proto("SoapySDRDevice_setDCOffsetMode", I, D, I, Z, C.c_bool)
    proto("SoapySDRDevice_listTimeSources", C.POINTER(S), D, C.POINTER(Z))
    proto("SoapySDRDevice_setTimeSource", I, D, S)
    proto("SoapySDRDevice_getTimeSource", C.c_void_p, D)
    proto("SoapySDRDevice_getHardwareTime", C.c_longlong, D, S)
    proto("SoapySDRStrings_clear", None, C.POINTER(C.POINTER(S)), Z)
    proto("SoapySDRDevice_getStreamMTU", Z, D, D)
    proto("SoapySDRDevice_activateStream", I, D, D, I, C.c_longlong, Z)
    proto("SoapySDRDevice_deactivateStream", I, D, D, I, C.c_longlong)
    proto("SoapySDRDevice_closeStream", I, D, D)
    proto("SoapySDRDevice_readStream", I, D, D, C.POINTER(C.c_void_p), Z, C.POINTER(I),
          C.POINTER(C.c_longlong), C.c_long)
    proto("SoapySDR_free", None, C.c_void_p)
    proto("SoapySDR_setLogLevel", None, I)
    # SoapySDR's own messages and, through SoapyUHD, UHD's: errors only by
    # default (UHD prints a dozen INFO lines per device open, PothosSDR a
    # VOLK warning on every start); SOAPY_SDR_LOG_LEVEL=6 shows them again
    lib.SoapySDR_setLogLevel(int(os.environ.get("SOAPY_SDR_LOG_LEVEL", 3)))
    api = lib.SoapySDR_getAPIVersion().decode()
    if api.startswith("0.7"):
        # 0.7: int setupStream(dev, SoapySDRStream **stream, dir, format, chans, n, args)
        proto("SoapySDRDevice_setupStream", I, D, C.POINTER(D), I, S, C.POINTER(Z), Z, C.c_void_p)
    else:
        proto("SoapySDRDevice_setupStream", D, D, I, S, C.POINTER(Z), Z, C.c_void_p)
    lib.api = api
    lib.path = path
    _LIB = lib
    return lib


def _str(lib, p) -> str:
    """A malloc'ed C string from the library: copy, then free."""
    if not p:
        return ""
    s = C.cast(p, C.c_char_p).value.decode(errors="replace")
    lib.SoapySDR_free(p)
    return s


def uhd_raw_io() -> bool:
    """Does the uhd.dll next to the SoapySDR library read USB with WinUSB's
    RAW_IO mode? Such a build imports the libusb (1.0.30+) function by name.
    Without it Windows has one USB read in flight at a time, which stops
    16-bit samples from a B210 at ~20-35 Msps."""
    path = find_library()
    if os.name != "nt" or not path or os.environ.get("UHD_USB_RAW_IO") == "0":
        return False
    try:
        return b"libusb_endpoint_set_raw_io" in (Path(path).parent / "uhd.dll").read_bytes()
    except OSError:
        return False


def enumerate_devices(args: str = "") -> list[dict]:
    lib = library()
    n = C.c_size_t()
    res = lib.SoapySDRDevice_enumerateStrArgs(args.encode(), C.byref(n))
    out = []
    for i in range(n.value):
        k = res[i]
        out.append({k.keys[j].decode(errors="replace"): k.vals[j].decode(errors="replace")
                    for j in range(k.size)})
    if res:
        lib.SoapySDRKwargsList_clear(res, n)
    return out


class Device:
    """One SoapySDR device, receive channel `channel`."""

    def __init__(self, args: str, channel: int = 0, stream_args: dict | None = None):
        self.stream_args = dict(stream_args or {})
        self.lib = lib = library()
        self.dev = lib.SoapySDRDevice_makeStrArgs(args.encode())
        if not self.dev:
            err = (lib.SoapySDRDevice_lastError() or b"").decode(errors="replace")
            raise RuntimeError(f"SoapySDR cannot open '{args}': {err}")
        self.ch = channel
        self.stream = None
        self.driver = _str(lib, lib.SoapySDRDevice_getDriverKey(self.dev))
        self.hardware = _str(lib, lib.SoapySDRDevice_getHardwareKey(self.dev))

    def _check(self, rc, what):
        if rc != 0:
            err = (self.lib.SoapySDRDevice_lastError() or b"").decode(errors="replace")
            raise RuntimeError(f"SoapySDR {what} failed ({rc}): {err}")

    # -- settings
    def set_rate(self, fs):
        self._check(self.lib.SoapySDRDevice_setSampleRate(self.dev, SOAPY_SDR_RX, self.ch, fs),
                    "setSampleRate")

    def rate(self) -> float:
        return self.lib.SoapySDRDevice_getSampleRate(self.dev, SOAPY_SDR_RX, self.ch)

    def set_freq(self, f):
        self._check(self.lib.SoapySDRDevice_setFrequency(self.dev, SOAPY_SDR_RX, self.ch, f, None),
                    "setFrequency")

    def freq(self) -> float:
        return self.lib.SoapySDRDevice_getFrequency(self.dev, SOAPY_SDR_RX, self.ch)

    def set_gain(self, g, element: str | None = None):
        if element:
            rc = self.lib.SoapySDRDevice_setGainElement(self.dev, SOAPY_SDR_RX, self.ch,
                                                        element.encode(), g)
        else:
            rc = self.lib.SoapySDRDevice_setGain(self.dev, SOAPY_SDR_RX, self.ch, g)
        self._check(rc, f"setGain {element or ''}")

    def gain(self) -> float:
        return self.lib.SoapySDRDevice_getGain(self.dev, SOAPY_SDR_RX, self.ch)

    def gain_range(self) -> tuple[float, float]:
        r = self.lib.SoapySDRDevice_getGainRange(self.dev, SOAPY_SDR_RX, self.ch)
        return r.minimum, r.maximum

    def set_bandwidth(self, bw):
        self._check(self.lib.SoapySDRDevice_setBandwidth(self.dev, SOAPY_SDR_RX, self.ch, bw),
                    "setBandwidth")

    def set_antenna(self, name):
        self._check(self.lib.SoapySDRDevice_setAntenna(self.dev, SOAPY_SDR_RX, self.ch,
                                                       name.encode()), "setAntenna")

    def set_dc_offset_mode(self, auto: bool):
        self.lib.SoapySDRDevice_setDCOffsetMode(self.dev, SOAPY_SDR_RX, self.ch, auto)

    # -- time
    def time_sources(self) -> list[str]:
        lib = self.lib
        n = C.c_size_t()
        res = lib.SoapySDRDevice_listTimeSources(self.dev, C.byref(n))
        out = [res[i].decode(errors="replace") for i in range(n.value)]
        if res:
            lib.SoapySDRStrings_clear(C.byref(res), n)
        return out

    def set_time_source(self, name: str):
        self._check(self.lib.SoapySDRDevice_setTimeSource(self.dev, name.encode()),
                    "setTimeSource")

    def time_source(self) -> str:
        return _str(self.lib, self.lib.SoapySDRDevice_getTimeSource(self.dev))

    def hardware_time(self, what: str = "") -> int:
        """Device time in ns; what="PPS": the time latched at the last PPS
        edge (SoapyUHD: get_time_last_pps)."""
        return self.lib.SoapySDRDevice_getHardwareTime(self.dev, what.encode())

    # -- streaming
    def set_stream_args(self, args: dict):
        """Stream arguments (e.g. UHD's WIRE=sc8); the stream is set up again
        on the next read when they change."""
        if dict(args) != self.stream_args:
            if self.stream:
                self.lib.SoapySDRDevice_closeStream(self.dev, self.stream)
                self.stream = None
            self.stream_args = dict(args)

    def _setup(self):
        if self.stream:
            return
        lib = self.lib
        chans = (C.c_size_t * 1)(self.ch)
        kw = None
        if self.stream_args:
            k = [str(v).encode() for v in self.stream_args]
            v = [str(v).encode() for v in self.stream_args.values()]
            kw = _Kwargs(len(k), (C.c_char_p * len(k))(*k), (C.c_char_p * len(v))(*v))
            self._kw = kw                                  # keep alive
        kwp = C.cast(C.byref(kw), C.c_void_p) if kw is not None else None
        if lib.api.startswith("0.7"):
            st = C.c_void_p()
            self._check(lib.SoapySDRDevice_setupStream(self.dev, C.byref(st), SOAPY_SDR_RX,
                                                       b"CF32", chans, 1, kwp), "setupStream")
            self.stream = st.value
        else:
            self.stream = lib.SoapySDRDevice_setupStream(self.dev, SOAPY_SDR_RX, b"CF32",
                                                         chans, 1, kwp)
            if not self.stream:
                self._check(-1, "setupStream")
        self.mtu = max(1024, int(lib.SoapySDRDevice_getStreamMTU(self.dev, self.stream)))

    def _stop(self):
        self.lib.SoapySDRDevice_deactivateStream(self.dev, self.stream, 0, 0)
        if self.driver.lower() == "hackrf":
            # SoapyHackRF (0.3.6) returns old buffers at once, over and over,
            # when a stream is activated a second time: set it up anew
            self.lib.SoapySDRDevice_closeStream(self.dev, self.stream)
            self.stream = None

    def read(self, n: int, timeout_s: float = 1.0) -> tuple[np.ndarray, str | None]:
        """Read n contiguous samples. Returns (samples, None), or the samples
        read so far and the error name when the stream breaks (overflow)."""
        self._setup()
        lib = self.lib
        buf = np.empty(n, dtype=np.complex64)
        chunk = max(self.mtu, 1 << 15)
        self._check(lib.SoapySDRDevice_activateStream(self.dev, self.stream, 0, 0, 0),
                    "activateStream")
        got = 0
        flags, t_ns = C.c_int(0), C.c_longlong(0)
        ptr = (C.c_void_p * 1)()
        timeouts = 0
        try:
            while got < n:
                m = min(chunk, n - got)
                ptr[0] = buf.ctypes.data + 8 * got
                r = lib.SoapySDRDevice_readStream(self.dev, self.stream, ptr, m, C.byref(flags),
                                                  C.byref(t_ns), int(timeout_s * 1e6))
                if r > 0:
                    got += r
                    continue
                if r == TIMEOUT and timeouts < 3:
                    timeouts += 1
                    continue
                return buf[:got], ERRORS.get(r, str(r))
        finally:
            self._stop()
        return buf, None

    def receive(self, n: int, timeout_s: float = 1.0):
        """Continuous reception: yields (n samples, None), or (None, error
        name) where samples were lost, and goes on after an overflow."""
        self._setup()
        lib = self.lib
        self._check(lib.SoapySDRDevice_activateStream(self.dev, self.stream, 0, 0, 0),
                    "activateStream")
        flags, t_ns = C.c_int(0), C.c_longlong(0)
        ptr = (C.c_void_p * 1)()
        chunk = max(self.mtu, 1 << 15)
        failures = 0
        try:
            while True:
                buf, got = np.empty(n, dtype=np.complex64), 0
                while got < n:
                    ptr[0] = buf.ctypes.data + 8 * got
                    r = lib.SoapySDRDevice_readStream(
                        self.dev, self.stream, ptr, min(chunk, n - got), C.byref(flags),
                        C.byref(t_ns), int(timeout_s * 1e6))
                    if r > 0:
                        got, failures = got + r, 0
                        continue
                    failures += 1
                    if failures > 5 or r not in (TIMEOUT, OVERFLOW):
                        raise RuntimeError(f"SoapySDR stream error {ERRORS.get(r, r)}")
                    if r == OVERFLOW:
                        got = 0
                        yield None, ERRORS[r]
                yield buf, None
        finally:
            self._stop()

    def close(self):
        if not getattr(self, "dev", None):
            return
        if self.stream:
            self.lib.SoapySDRDevice_closeStream(self.dev, self.stream)
            self.stream = None
        self.lib.SoapySDRDevice_unmake(self.dev)
        self.dev = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

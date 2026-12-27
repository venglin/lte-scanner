"""SDR layer without hardware: SoapySDR sources (HackRF / USRP B2xx) driven
through a fake device, driver selection, UHD image lookup, monitor AGC."""
import os

import numpy as np
import pytest

from ltescan import cli, sdr, soapy


class FakeDevice:
    """Stands in for ltescan.soapy.Device."""

    def __init__(self, args, channel=0, stream_args=None, driver="b200", errors=()):
        self.args, self.ch = args, channel
        self.stream_args = dict(stream_args or {})
        self.driver = driver
        self.hardware = "B210" if driver == "b200" else "HackRF One"
        self.calls = []
        self.errors = list(errors)            # error names returned by the next reads
        self.gains = {}

    def gain_range(self):
        return 0.0, 76.0

    def set_gain(self, g, element=None):
        self.gains[element] = g

    def set_rate(self, fs):
        self.calls.append(("rate", fs))

    def set_freq(self, f):
        self.calls.append(("freq", f))

    def set_bandwidth(self, bw):
        self.calls.append(("bw", bw))

    def set_antenna(self, name):
        self.calls.append(("antenna", name))

    def set_stream_args(self, a):
        self.stream_args = dict(a)

    def read(self, n):
        if self.errors:
            return np.zeros(n // 2, np.complex64), self.errors.pop(0)
        return np.arange(n).astype(np.complex64), None

    def close(self):
        pass


@pytest.fixture
def fake(monkeypatch):
    made = []
    monkeypatch.setattr(soapy, "uhd_raw_io", lambda: False)

    def make(driver="b200", errors=()):
        def factory(args, channel=0, stream_args=None):
            d = FakeDevice(args, channel, stream_args, driver, errors)
            made.append(d)
            return d
        monkeypatch.setattr(soapy, "Device", factory)
        return made
    return make


def test_usrp_source_gain_wire_format_and_retune(fake, monkeypatch):
    made = fake("b200")
    monkeypatch.setattr(sdr, "WINDOWS", False)
    s = sdr.SoapySource("driver=uhd,type=b200", gain=None, antenna="RX2", settle_ms=1)
    d = made[0]
    assert s.agc_gain == pytest.approx(0.7 * 76)          # default: 70 % of the range
    assert ("antenna", "RX2") in d.calls
    assert s.max_rate == 40e6
    c = s.capture(800e6, 15.36e6, 1000, bb_filter=12e6)
    assert len(c.x) == 1000 and c.x[0] == int(1e-3 * 15.36e6)   # settle samples dropped
    assert d.stream_args == {}                           # 16-bit samples up to 20 Msps
    n_set = len(d.calls)
    s.capture(810e6, 15.36e6, 1000, bb_filter=12e6)
    assert d.calls[n_set:] == [("freq", 810e6)]          # same rate/filter: not set again
    s.capture(810e6, 30.72e6, 1000)
    assert d.stream_args == {"WIRE": "sc8"}              # 8-bit samples above 20 Msps
    s.agc_gain = 100
    assert s.agc_gain == 76 and d.gains[None] == 76      # clipped to the range


def test_usrp_with_raw_io_keeps_16_bit_samples(fake, monkeypatch):
    made = fake("b200")
    monkeypatch.setattr(soapy, "uhd_raw_io", lambda: True)
    s = sdr.SoapySource("driver=uhd,type=b200,num_recv_frames=64", settle_ms=1)
    assert s.max_rate == 56e6
    assert s.args == "driver=uhd,type=b200,num_recv_frames=64,recv_frame_size=16360"
    s.capture(810e6, 40e6, 1000)
    assert made[0].stream_args == {}


def test_usrp_on_windows_without_raw_io(fake, monkeypatch):
    made = fake("b200")
    monkeypatch.setattr(sdr, "WINDOWS", True)
    s = sdr.SoapySource("driver=uhd,type=b200", settle_ms=1)
    assert s.max_rate == 40e6
    assert s.args == "driver=uhd,type=b200,recv_frame_size=16360,num_recv_frames=512"
    s.capture(810e6, 15.36e6, 1000)
    assert made[0].stream_args == {}
    s.capture(810e6, 40e6, 1000)
    assert made[0].stream_args == {"spp": 3834}          # 16 bits, one USB read per packet
    s = sdr.SoapySource("driver=uhd,recv_frame_size=8176", settle_ms=1)
    s.capture(810e6, 40e6, 1000)
    assert s.max_rate == 40e6 and made[1].stream_args == {"WIRE": "sc8"}   # the user's smaller frame


def test_raw_io_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(soapy, "find_library", lambda: str(tmp_path / "SoapySDR.dll"))
    monkeypatch.delenv("UHD_USB_RAW_IO", raising=False)
    assert not soapy.uhd_raw_io()                        # no uhd.dll there
    (tmp_path / "uhd.dll").write_bytes(b"\0libusb_open\0")
    assert not soapy.uhd_raw_io()
    (tmp_path / "uhd.dll").write_bytes(b"\0libusb_endpoint_set_raw_io\0")
    assert soapy.uhd_raw_io() == (os.name == "nt")
    monkeypatch.setenv("UHD_USB_RAW_IO", "0")
    assert not soapy.uhd_raw_io()


def test_hackrf_through_soapy_uses_gain_elements(fake):
    made = fake("hackrf")
    s = sdr.SoapySource("driver=hackrf", lna=33, vga=31, amp=True)
    assert made[0].gains == {"LNA": 32, "VGA": 30, "AMP": 14}
    assert s.agc_name == "VGA" and s.agc_gain == 30 and s.max_rate == 20e6
    s.agc_gain = 25
    assert made[0].gains["VGA"] == 24
    s.capture(800e6, 20e6, 100, bb_filter=15e6)
    assert ("bw", 15e6) in made[0].calls                 # a MAX2837 filter width


def test_overflow_retries_then_fails(fake):
    fake("b200", errors=["OVERFLOW", "OVERFLOW"])
    s = sdr.SoapySource("driver=uhd", settle_ms=0)
    assert len(s.capture(800e6, 10e6, 500).x) == 500     # third read is clean
    fake("b200", errors=["OVERFLOW"] * 4)
    s = sdr.SoapySource("driver=uhd", settle_ms=0)
    with pytest.raises(RuntimeError, match="OVERFLOW"):
        s.capture(800e6, 10e6, 500)


def test_ppm_correction(fake):
    made = fake("b200")
    s = sdr.SoapySource("driver=uhd", ppm=2.0, settle_ms=0)
    s.capture(1e9, 10e6, 10)
    assert ("freq", pytest.approx(1e9 / (1 + 2e-6))) in made[0].calls
    assert ("rate", pytest.approx(10e6 / (1 + 2e-6))) in made[0].calls


def test_uhd_images_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("UHD_IMAGES_DIR", str(tmp_path))
    assert sdr.uhd_images_dir() == str(tmp_path)
    monkeypatch.delenv("UHD_IMAGES_DIR")
    img = tmp_path / "share" / "uhd" / "images"
    monkeypatch.setattr(sdr, "_uhd_image_dirs", lambda: [tmp_path / "none", img])
    assert sdr.uhd_images_dir() is None
    img.mkdir(parents=True)
    (img / "usrp_b200_fw.hex").write_text(":00000001FF\n")
    assert sdr.uhd_images_dir() == str(img)


def test_open_uhd_without_images(monkeypatch):
    monkeypatch.setattr(sdr, "uhd_images_dir", lambda: None)
    with pytest.raises(RuntimeError, match="uhd_images_downloader"):
        sdr.open_uhd()


def test_auto_driver_selection(monkeypatch):
    chosen = []
    monkeypatch.setattr(sdr, "open_uhd", lambda **kw: chosen.append("uhd") or "U")
    monkeypatch.setattr(sdr, "HackRfTransfer", lambda **kw: chosen.append("hackrf") or "H")
    monkeypatch.setattr(sdr, "detect_devices", lambda: ["uhd"])
    assert sdr.open_sdr("auto") == "U"
    monkeypatch.setattr(sdr, "detect_devices", lambda: ["hackrf", "uhd"])
    assert sdr.open_sdr("auto") == "H"                   # a HackRF keeps priority
    monkeypatch.setattr(sdr, "detect_devices", lambda: [])
    assert sdr.open_sdr("auto") == "H"                   # nothing found: as before
    assert sdr.open_sdr("uhd") == "U"
    assert chosen == ["uhd", "hackrf", "hackrf", "uhd"]


class _AgcSource(sdr.IqSource):
    agc_name = "gain"

    def __init__(self, g):
        self.g = g

    @property
    def agc_gain(self):
        return self.g

    @agc_gain.setter
    def agc_gain(self, v):
        self.g = v


def test_monitor_agc_generic_gain():
    s = _AgcSource(50.0)
    s.agc_max = 50.0
    loud = np.full(100, 1.0 + 0j, np.complex64)
    quiet = np.full(100, 0.1 + 0j, np.complex64)
    cli._monitor_agc(s, loud)
    assert s.agc_gain == 44
    cli._monitor_agc(s, quiet)
    assert s.agc_gain == 46
    for _ in range(5):
        cli._monitor_agc(s, quiet)
    assert s.agc_gain == 50                              # never above the requested gain
    cli._monitor_agc(sdr.IqSource(), loud)               # no adjustable gain: no-op


# ------------------------------------------------------------------ PPS
class FakeTime:
    def __init__(self):
        self.t = 100.0

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


class PpsModel:
    """Device time of a receiver whose clock is off by `ppm`: PPS edges at
    every whole host second + 0.3, latched with 62.5 ns ticks. A rate change
    makes the device time jump, and the latched value stays stale until the
    next edge."""

    def __init__(self, ft, ppm=-0.9):
        self.ft, self.ppm, self.base, self.on = ft, ppm, 1.7, True
        self.latched = (None, 123456789)

    def edge_time(self, n):
        dev = self.base + (n + 0.3) * (1 + self.ppm * 1e-6)
        return int(round(dev * 16e6)) * 62.5

    def read(self):
        n = int(np.floor(self.ft.t - 0.3))
        if self.on and n != self.latched[0]:
            self.latched = (n, int(self.edge_time(n)))
        return self.latched[1]

    def jump(self):
        self.base += 7.25

    def drift(self, ppm):
        """New frequency from now on, device time continuous."""
        self.base += (self.ft.t + 0.3) * (self.ppm - ppm) * 1e-6
        self.ppm = ppm


def test_pps_clock_estimate_jump_and_window():
    ft = FakeTime()
    m = PpsModel(ft, ppm=-0.9)
    clk = sdr.PpsClock(m.read, window=20, clock=ft.monotonic, sleep=ft.sleep)
    assert clk.measure(10) == pytest.approx(-0.9, abs=0.01)
    assert clk.span() >= 10
    for _ in range(60):                                   # read every 2.5 s: whole seconds
        ft.t += 2.5                                       # follow by rounding
        clk.poll()
    assert clk.span() <= 20 + 3                          # only the last window is fitted
    assert clk.estimate() == pytest.approx(-0.9, abs=0.01)
    m.jump()                                             # device time jumps unnoticed:
    ft.t += 1.0
    clk.poll()                                           # restart from the new edge
    assert clk.span() == 0 and clk.estimate() is None
    m.jump()
    clk.reset()                                          # after a rate change: the stale
    assert not clk.poll()                                # latched value is ignored
    ft.t += 1.0
    assert clk.poll() and len(clk.edges) == 1


def test_pps_clock_without_edges():
    ft = FakeTime()
    m = PpsModel(ft)
    m.on = False
    clk = sdr.PpsClock(m.read, clock=ft.monotonic, sleep=ft.sleep)
    with pytest.raises(RuntimeError, match="no PPS edges"):
        clk.measure(10)


def test_soapy_source_pps_tracking(fake, monkeypatch):
    ft = FakeTime()
    monkeypatch.setattr(sdr.time, "monotonic", ft.monotonic)
    monkeypatch.setattr(sdr.time, "sleep", ft.sleep)
    m = PpsModel(ft, ppm=-0.9)
    made = fake("b200")
    s = sdr.SoapySource("driver=uhd", settle_ms=0)
    d = made[0]
    d.time_sources = lambda: ["none", "internal", "external", "gpsdo"]
    d.set_time_source = lambda name: d.calls.append(("time_source", name))
    d.hardware_time = lambda what="": m.read() if what == "PPS" else 0
    orig_rate = d.set_rate
    d.set_rate = lambda fs: (orig_rate(fs), m.jump())     # the master clock follows the rate
    logs = []
    s.log = logs.append
    assert s.start_pps(5) == pytest.approx(-0.9, abs=0.02)
    assert ("time_source", "external") in d.calls
    s.capture(1e9, 10e6, 10)
    assert d.calls[-2] == ("rate", pytest.approx(10e6 / (1 - 0.9e-6), rel=1e-8))
    n_rate = sum(c[0] == "rate" for c in d.calls)
    for _ in range(12):                                   # same clock: no retune
        ft.t += 1.0
        s.capture(1e9, 10e6, 10)
    assert sum(c[0] == "rate" for c in d.calls) == n_rate
    m.drift(-1.3)                                         # the oscillator drifts
    for _ in range(12):
        ft.t += 1.0
        s.capture(1e9, 10e6, 10)
    assert s.ppm == pytest.approx(-1.3, abs=0.02)
    assert ("freq", pytest.approx(1e9 / (1 + s.ppm * 1e-6))) in d.calls
    last = [x for x in logs if "->" in x][-1]               # converged and said so
    assert float(last.split("->")[1].split()[0]) == pytest.approx(-1.3, abs=0.02)
    m.on = False                                          # GPS lost: keep the last value
    ft.t += 5.0
    s.capture(1e9, 10e6, 10)
    assert any("no edges" in x for x in logs) and s.ppm == pytest.approx(-1.3, abs=0.02)


@pytest.mark.parametrize("live", ["external", "gpsdo", None])
def test_pps_source_fallback(fake, monkeypatch, live):
    ft = FakeTime()
    monkeypatch.setattr(sdr.time, "monotonic", ft.monotonic)
    monkeypatch.setattr(sdr.time, "sleep", ft.sleep)
    m = PpsModel(ft, ppm=-0.9)
    m.on = False
    made = fake("b200")
    s = sdr.SoapySource("driver=uhd", settle_ms=0)
    d = made[0]
    d.time_sources = lambda: ["none", "internal", "external", "gpsdo"]
    d.set_time_source = lambda name: setattr(m, "on", name == live)
    d.hardware_time = lambda what="": m.read()
    if live is None:
        with pytest.raises(RuntimeError, match="external or gpsdo"):
            s.start_pps(5)
    else:
        assert s.start_pps(5) == pytest.approx(-0.9, abs=0.02) and m.on


def test_pps_needs_external_time_input(fake):
    fake("hackrf")
    s = sdr.SoapySource("driver=hackrf")
    s.dev.time_sources = lambda: []
    with pytest.raises(RuntimeError, match="no external time"):
        s.start_pps()
    with pytest.raises(RuntimeError, match="needs a USRP"):
        sdr.IqSource().start_pps()


def test_parse_ppm():
    assert cli.parse_ppm("pps") == "pps" and cli.parse_ppm("PPS") == "pps"
    assert cli.parse_ppm("-0.9") == -0.9
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        cli.parse_ppm("gps")
    a = cli.build_parser().parse_args(["scan", "--band", "20", "--ppm", "pps"])
    assert a.ppm == "pps" and a.pps_time == 10.0

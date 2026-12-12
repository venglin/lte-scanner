"""SDR layer without hardware: SoapySDR sources (HackRF / USRP B2xx) driven
through a fake device, driver selection, UHD image lookup, monitor AGC."""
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

    def make(driver="b200", errors=()):
        def factory(args, channel=0, stream_args=None):
            d = FakeDevice(args, channel, stream_args, driver, errors)
            made.append(d)
            return d
        monkeypatch.setattr(soapy, "Device", factory)
        return made
    return make


def test_usrp_source_gain_wire_format_and_retune(fake):
    made = fake("b200")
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

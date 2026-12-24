"""GSM monitor: CCCH messages and identity removal, gapless tracking, sample
streams of the receivers (fakes), the command itself."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ltescan import sdr, soapy
from ltescan.cli import main
from ltescan.export import GSMTAP_CCCH, PcapSink, gsmtap_frame
from ltescan.gsm.ccch import sanitize
from ltescan.gsm.monitor import Tracker
from ltescan.gsm.params import HYPERFRAME
from ltescan.gsm.synth import FILL, BtsConfig

from test_export import TSHARK
from test_gsm import FC, ONE, on_air


def pad(*parts) -> bytes:
    b = b"".join(bytes(p) for p in parts)
    return b + b"\x2b" * (23 - len(b))


TMSI = b"\xDE\xAD\xBE\xEF"
IMSI = bytes([8, 0x29, 0x06, 0x30, 0x21, 0x43, 0x65, 0x87, 0x99])     # LV
PAGE1 = pad([0x15 + 0x2C, 6, 0x21, 0], IMSI, [0x17, 5, 0xF4], TMSI)
PAGE2 = pad([0x2D, 6, 0x22, 0], TMSI, TMSI, [0x17, 5, 0xF4], TMSI)
PAGE3 = pad([0x4D, 6, 0x24, 0], TMSI * 4)
NO_PAGE = pad([0x15, 6, 0x21, 0, 1, 0xF0])
IA_CS = pad([0x2D, 6, 0x3F, 0, 0x41, 0x60, 50, 0x7A, 0x11, 0x22, 7, 0])
IA_PS = pad([0x2D, 6, 0x3F, 0x10, 0x08, 0x60, 50, 0x7A, 0x11, 0x22, 3, 0], [0xD0], TMSI)
MESSAGES = [PAGE1, FILL, PAGE2, IA_CS, PAGE3, NO_PAGE, IA_PS]


def test_identities_never_leave():
    kinds = []
    for m in MESSAGES:
        out, i = sanitize(m)
        assert len(out) == 23 and TMSI not in out and IMSI[2:] not in out
        assert sanitize(out)[0] == out
        kinds.append((i.kind, i.tmsi, i.imsi, i.cs, i.ps, i.ta))
    assert kinds == [("PAG", 1, 1, 0, 0, ()), ("idle", 0, 0, 0, 0, ()), ("PAG", 3, 0, 0, 0, ()),
                     ("IA", 0, 0, 1, 0, (7,)), ("PAG", 4, 0, 0, 0, ()), ("idle", 0, 0, 0, 0, ()),
                     ("IA", 0, 0, 0, 1, (3,))]
    assert sanitize(PAGE1)[0][4:13] == bytes([8, 9]) + bytes(7)          # only the type
    # damaged or unknown messages are zeroed
    assert TMSI not in sanitize(pad([0x15, 6, 0x21, 0, 60], TMSI))[0]
    assert sanitize(pad([0x15, 6, 0x77], TMSI))[0] == bytes([0x15, 6, 0x77]) + bytes(20)
    assert sanitize(pad([0x15, 3, 0x21], TMSI))[0] == bytes(23)
    rng = np.random.default_rng(0)
    for t in (0x21, 0x22, 0x24, 0x3F, 0x39, 0x3A):
        for _ in range(200):                                  # never raises
            m = bytes([rng.integers(256), 6, t]) + rng.integers(0, 256, 20, np.uint8).tobytes()
            assert len(sanitize(m)[0]) == 23


@pytest.mark.skipif(TSHARK is None, reason="tshark not installed")
def test_masked_messages_stay_valid(tmp_path):
    f = tmp_path / "c.pcap"
    sink = PcapSink(str(f))
    for m in MESSAGES:
        sink.send(gsmtap_frame(sanitize(m)[0], 50, 6, GSMTAP_CCCH), 1.0, b"gsmtap")
    sink.close()
    t = subprocess.run([TSHARK, "-r", str(f), "-V"], capture_output=True, text=True).stdout
    for s in ("Paging Request Type 1", "Paging Request Type 2", "Paging Request Type 3",
              "Immediate Assignment"):
        assert s in t
    assert "Malformed" not in t and "deadbeef" not in t.lower()


@pytest.mark.parametrize("combined", [False, True])
def test_tracker_decodes_every_block_once(combined):
    """Pieces cut anywhere, 15 ppm clock error, a hyperframe wrap."""
    cfg = BtsConfig(50, 0o25, fn0=HYPERFRAME - 300, combined=combined, ccch=MESSAGES)
    x = on_air([(cfg, 0.2, 777, ONE)], 2e6, 4.0, clock_ppm=15.0, noise=0.02)
    tr = Tracker(50, 2e6, FC)
    rng = np.random.default_rng(1)
    blocks, i = [], 0
    while i < len(x):
        n = int(rng.integers(50_000, 700_000))
        blocks += tr.feed(x[i:i + n])
        i += n
    assert tr.info.ccch_conf == int(combined) and tr.info.ci == 0xABCD
    assert tr.stats.lost == 0
    ok = tr.stats.blocks
    assert ok["BCCH"][0] == ok["BCCH"][1] >= 15 and ok["CCCH"][0] == ok["CCCH"][1]
    fn = [(b.fn - cfg.fn0) % HYPERFRAME for b in blocks]
    assert fn == sorted(set(fn))
    t = np.array([b.t for b in blocks])
    want = (np.array(fn) * 5000 - 777) / 1625e3 * 6 / 4 * (1 + 15e-6)
    assert np.abs(t - want).max() < 30e-6
    # no CCCH block is missing once SI3 has told the configuration
    slots = {6, 12, 16} if combined else {6, 12, 16, 22, 26, 32, 36, 42, 46}
    last = [b.fn // 51 for b in blocks][-20]
    assert {b.fn % 51 for b in blocks if b.channel == "CCCH" and b.fn // 51 == last} <= slots
    n_mf = len({b.fn // 51 for b in blocks[-60:]})
    assert ok["CCCH"][1] >= (3 if combined else 9) * (n_mf - 2)
    assert tr.stats.messages["PAG"] and tr.stats.messages["IA"]
    assert all(TMSI not in b.data for b in blocks)


def test_tracker_recovers_after_a_gap():
    x = on_air([(BtsConfig(50, ccch=MESSAGES), 0.2, 0, ONE)], 2e6, 4.5)
    tr = Tracker(50, 2e6, FC)
    n = 500_000
    blocks = []
    for i in range(0, 4_000_000, n):
        blocks += tr.feed(x[i:i + n])
    tr.gap()
    lost_at = len(blocks)
    for i in range(4_123_457, len(x), n):                    # samples missing: new timing
        blocks += tr.feed(x[i:i + n])
    assert tr.stats.lost == 1 and len(blocks) > lost_at + 50
    # silently lost samples are noticed as well
    tr = Tracker(50, 2e6, FC)
    blocks = [b for i in range(0, 3_000_000, n) for b in tr.feed(x[i:i + n])]
    blocks = [b for i in range(3_050_001, len(x), n) for b in tr.feed(x[i:i + n])]
    assert tr.stats.lost == 1 and len(blocks) > 40


# --------------------------------------------------------------- streams
@pytest.mark.skipif(os.name == "nt", reason="repeated captures on Windows")
def test_hackrf_transfer_stream(tmp_path):
    prog = tmp_path / "fake.py"
    prog.write_text("import sys\n"
                    "assert sys.argv[1:3] == ['-r', '-'] and '-n' not in sys.argv\n"
                    "if '1000' in sys.argv: sys.exit('no HackRF')\n"
                    "i = 0\n"
                    "while True:\n"
                    "    sys.stdout.buffer.write(bytes((i + k) % 100 for k in range(1000)))\n"
                    "    i += 1000\n")
    src = sdr.HackRfTransfer(exe=[sys.executable, str(prog)], settle_ms=10)
    st = sdr.threaded(src.stream(945e6, 1e4, 500))
    a = np.concatenate([next(st) for _ in range(6)])
    st.close()
    want = (np.arange(200, 6200) % 100).reshape(-1, 2) / 128                # settle: 100 samples
    assert np.allclose(a, want[:, 0] + 1j * want[:, 1])
    with pytest.raises(RuntimeError, match="no HackRF"):
        next(sdr.threaded(src.stream(1000, 1e4, 500)))


def test_soapy_receive_reports_overflow(monkeypatch):
    """soapy.Device.receive against a fake C library."""
    script = [500, 500, 600, soapy.OVERFLOW, 1000, soapy.TIMEOUT, 400, 600, -2]

    class Lib:
        active = closed = 0

        def SoapySDRDevice_closeStream(self, *a):
            self.closed += 1

        def SoapySDRDevice_activateStream(self, *a):
            self.active += 1
            return 0

        def SoapySDRDevice_deactivateStream(self, *a):
            self.active -= 1
            return 0

        def SoapySDRDevice_readStream(self, dev, st, ptr, n, *a):
            return min(script.pop(0), n)

    d = object.__new__(soapy.Device)
    d.lib, d.dev, d.stream, d.mtu, d.driver = Lib(), None, 1, 1024, "HackRF"
    monkeypatch.setattr(soapy.Device, "_setup", lambda self: setattr(self, "stream", 1))
    assert len(d.read(500)[0]) == 500
    assert d.stream is None and d.lib.closed == 1            # SoapyHackRF: a new stream each time
    d.driver = "b200"
    assert len(d.read(500)[0]) == 500
    assert d.stream == 1 and d.lib.closed == 1               # a USRP keeps it
    got = d.receive(1000)
    assert next(got) == (None, "OVERFLOW")
    assert len(next(got)[0]) == 1000 and len(next(got)[0]) == 1000
    with pytest.raises(RuntimeError, match="STREAM_ERROR"):
        next(got)
    assert d.lib.active == 0


def test_slow_consumer_gets_a_gap():
    import time

    def pieces():
        for i in range(50):
            yield np.full(1, i)
    st = sdr.threaded(pieces(), depth=8)
    first = next(st)
    time.sleep(0.3)
    rest = list(st)
    assert first[0] == 0 and len(rest) < 50


# ------------------------------------------------------------------- CLI
def test_cli_monitor_on_a_usrp(monkeypatch, capsys, tmp_path):
    x = on_air([(BtsConfig(50, ccch=MESSAGES), 0.3, 0, ONE)], 4e6, 5.0, fc=945.7e6)

    class B210:
        driver, hardware = "b200", "B210"

        def __init__(self, *a, **k):
            self.calls = {}

        def gain_range(self):
            return 0.0, 76.0

        def __getattr__(self, name):
            if name.startswith("set_"):
                return lambda *a: self.calls.__setitem__(name, a)
            raise AttributeError(name)

        def read(self, n):
            return x[:n] * (4 if self.calls["set_gain"][0] > 45 else 1), None

        def receive(self, n):
            assert self.calls["set_freq"] == (945.7e6,) and self.calls["set_rate"] == (4e6,)
            for i in range(0, len(x), n):
                if i == 8 * n:
                    yield None, "OVERFLOW"
                yield x[i:i + n], None

        def close(self):
            pass

    monkeypatch.setattr(soapy, "Device", B210)
    monkeypatch.setattr(sdr, "uhd_images_dir", lambda: "/images")
    monkeypatch.setenv("UHD_IMAGES_DIR", "/images")
    pcap, csv = tmp_path / "m.pcap", tmp_path / "m.csv"
    assert main(["gsm-monitor", "--driver", "uhd", "--arfcn", "50", "--gain", "50", "--interval",
                 "1", "--pcap", str(pcap), "--csv", str(csv)]) == 0
    err = capsys.readouterr().err
    assert "RX gain lowered to 44 dB" in err                 # clipping, before the stream
    assert "BSIC 25, PLMN 001-01, LAC 4660, CI 43981" in err and "sync lost 1x" in err
    rows = csv.read_text().splitlines()
    assert len(rows) == 6 and rows[0].startswith("time,arfcn,bsic")
    raw = pcap.read_bytes()
    assert TMSI not in raw and len(raw) > 5000


def test_cli_monitor_file_without_a_cell(tmp_path):
    f = tmp_path / "n.cs8"
    rng = np.random.default_rng(0)
    sdr.write_iq(f, 0.1 * (rng.normal(size=2_000_000) + 1j * rng.normal(size=2_000_000)), 2e6, FC)
    assert main(["gsm-monitor", "--file", str(f), "--arfcn", "50"]) == 1
    with pytest.raises(SystemExit):
        main(["gsm-monitor", "--file", str(f), "--arfcn", "300"])

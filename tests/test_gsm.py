"""GSM: channel coding, GMSK modem, System Information, cell search on
synthetic BCCH carriers, GSMTAP export and the USRP path (fake SoapySDR)."""
import json
import re
import socket
import subprocess

import numpy as np
import pytest

from ltescan import sdr, soapy
from ltescan.cli import main
from ltescan.dsp import mix, resample, stretch
from ltescan.export import PcapSink, gsmtap_frame
from ltescan.gsm import coding, modem, si, synth
from ltescan.gsm.params import BANDS, FS, HYPERFRAME, arfcn_to_freq, arfcns_between
from ltescan.gsm.search import gsm_search, plan_captures

from test_export import TSHARK

FC = 945.1e6                          # between ARFCN 50 and 51


def on_air(cells, fs, seconds, fc=FC, clock_ppm=0.0, noise=0.01, seed=0):
    """Capture of `cells` [(config, amplitude, delay in samples, taps)] by a
    receiver whose oscillator is off by clock_ppm."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    out = np.zeros(n, np.complex64)
    lo = fc * (1 + clock_ppm * 1e-6)
    for cfg, amp, delay, taps in cells:
        s = synth.generate(cfg, int(seconds / 4.6e-3) + 6 + delay // 5000)[delay:]
        s = np.convolve(s, taps)
        x = resample(s.astype(np.complex64), FS, fs)
        x = mix(x, arfcn_to_freq(cfg.arfcn) - lo, fs)
        out += amp * stretch(x, 1 / (1 + clock_ppm * 1e-6))[:n]
    return out + noise * (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)


ONE = np.array([1.0])
# two paths 1.5 symbols (5.5 us) apart
ECHO = np.array([1, 0, 0, 0, 0, 0, 0.6j])


# ---------------------------------------------------------------- coding
def test_arfcn_raster():
    assert [arfcn_to_freq(n) / 1e6 for n in (0, 124, 975, 955, 512, 885, 128)] == \
        pytest.approx([935.0, 959.8, 925.2, 921.2, 1805.2, 1879.8, 869.2])
    for band in BANDS.values():
        f = [arfcn_to_freq(n) for n in band]
        assert f == sorted(f)
    assert arfcns_between(934.7e6, 935.3e6) == [1023, 0, 1]
    with pytest.raises(ValueError):
        arfcn_to_freq(300)


def test_sch_and_xcch_coding():
    rng = np.random.default_rng(1)
    for fn in (1, 41, 1326 * 2047 + 1325 - 1325 % 51 + 1, 987654 // 51 * 51 + 31):
        fn %= HYPERFRAME
        llr = 1 - 2.0 * coding.sch_encode(0o47, fn) + rng.normal(0, 0.5, 78)
        assert coding.sch_decode(llr[None]) == [(0o47, fn)]
    assert coding.sch_decode(rng.normal(size=(20, 78))).count(None) >= 19
    msg = bytes(rng.integers(0, 256, 23, dtype=np.uint8))
    e = coding.xcch_encode(msg)
    assert e.shape == (4, 114)
    llr = 1 - 2.0 * e
    llr[2] = 0                                             # a whole burst lost
    assert coding.xcch_decode(np.array([llr, rng.normal(size=(4, 114))])) == [msg, None]


@pytest.mark.parametrize("taps", [ONE, ECHO])
def test_modem_equalizes_multipath(taps):
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, (20, 114))
    y = np.concatenate([np.convolve(modem.modulate(modem.normal_burst(b, 5)), taps)[:625]
                        for b in bits])
    y = np.concatenate([np.zeros(20), y, np.zeros(20)])
    y = y + 0.1 * (rng.normal(size=len(y)) + 1j * rng.normal(size=len(y)))
    r = modem.symbols(y, 20 - 4 + 625 * np.arange(20))
    soft = modem.equalize(r, *modem.estimate(r, 5))
    got = np.concatenate([soft[:, 3:60], soft[:, 88:145]], axis=1) < 0
    assert np.mean(got != bits) < 0.005


# ---------------------------------------------------- System Information
def test_system_information_fields():
    c = synth.BtsConfig(mcc="310", mnc="410", barred=True)
    info = si.SystemInfo()
    for m in synth.si_messages(c).values():
        assert len(m) == 23
        info.add(m)
    assert (info.plmn, info.lac, info.ci, info.barred) == ("310-410", 0x1234, 0xABCD, True)
    assert info.cell_arfcns == [50] and info.neighbours == [12, 33, 77]
    assert (info.rxlev_access_min, info.hysteresis_db, info.t3212_h) == (-102, 6, 2.0)
    assert (info.bs_ag_blks_res, info.bs_pa_mfrms, info.ccch_conf) == (2, 5, 0)
    assert si.si_type(synth.FILL) is None


@pytest.mark.skipif(TSHARK is None, reason="tshark not installed")
def test_frequency_lists_agree_with_wireshark(tmp_path):
    """Every coding format (bit map 0, 1024/512/256/128 range, variable bit
    map) with random contents against Wireshark's own decoder."""
    rng = np.random.default_rng(3)
    lists = []
    for head in (0x00, 0x80, 0x84, 0x88, 0x8A, 0x8C, 0x8E):
        for i in range(6):
            b = bytearray(rng.integers(0, 256, 16, dtype=np.uint8).tobytes())
            keep = 0x0F if head == 0 else 0x03 if head in (0x80, 0x84) else 0x01
            b[0] = head | (b[0] & keep)
            if head and head != 0x8E and i % 2:            # a short list: zeros at the end
                b[7:] = bytes(9)
            lists.append(bytes(b))
    f = tmp_path / "si1.pcap"
    sink = PcapSink(str(f))
    for b in lists:
        sink.send(gsmtap_frame(bytes([0x55, 6, 0x19]) + b + b"\xb9\0\0\x2b", 50, 51), 1.0,
                  b"gsmtap")
    sink.close()
    out = subprocess.run([TSHARK, "-r", str(f), "-V"], capture_output=True, text=True).stdout
    theirs = [sorted({int(n) for n in m.split()})
              for m in re.findall(r"List of ARFCNs =([ \d]*)", out)]
    assert len(theirs) == len(lists)
    for b, t in zip(lists, theirs):
        mine = si.decode_freq_list(b)
        if (b[0] & 0xCE) == 0x8E:                          # variable bit map: tshark
            mine = mine[:55]                               # prints 55 entries at most
        assert mine == t, b.hex()


# ---------------------------------------------------------------- search
def test_wideband_search():
    """Three cells of different strength, an echo, a spur, a clock error."""
    cells = [(synth.BtsConfig(50, 0o25, ci=1), 0.2, 4321, ONE),
             (synth.BtsConfig(44, 0o31, fn0=777777, ci=2, seed=1), 0.05, 99999, ECHO),
             (synth.BtsConfig(56, 0o07, fn0=HYPERFRAME - 100, ci=3, seed=2), 0.03, 0, ONE)]
    x = on_air(cells, 4e6, 2.0, clock_ppm=12.0, noise=0.012)
    x += 0.1 * np.exp(2j * np.pi * 0.31e6 / 4e6 * np.arange(len(x)))
    found = {c.arfcn: c for c in gsm_search(x, 4e6, FC) if c.confirmed}
    assert sorted(found) == [44, 50, 56]
    for cfg, *_ in cells:
        c = found[cfg.arfcn]
        assert (c.bsic, c.info.ci, c.info.plmn) == (cfg.bsic, cfg.ci, "001-01")
        assert c.si_names == ["SI1", "SI2", "SI3", "SI4"]
        assert c.ppm == pytest.approx(12.0, abs=0.1)
    c = found[50]
    # the frame number is the one on the air at that time
    t_fn0 = -4321 / FS
    assert (c.t_frame0 + synth.BtsConfig().fn0 * 5000 / FS) == \
        pytest.approx(t_fn0, abs=60e-6)
    assert found[50].rx_dbfs - found[56].rx_dbfs == pytest.approx(16.5, abs=1)


@pytest.mark.parametrize("snr", [2.0])
def test_weak_cell(snr):
    noise = 0.1 * 10 ** (-snr / 20) * np.sqrt(4e6 / 200e3 / 2)
    x = on_air([(synth.BtsConfig(50), 0.1, 1000, ONE)], 4e6, 2.0, noise=noise)
    c, = gsm_search(x, 4e6, FC, [50])
    assert c.n_sch > 0.8 * c.n_sch_seen and c.info.ci == 0xABCD
    assert c.snr_db == pytest.approx(snr, abs=2)


def test_nothing_in_noise_tones_or_short_captures():
    rng = np.random.default_rng(5)
    x = (rng.normal(size=4_000_000) + 1j * rng.normal(size=4_000_000)).astype(np.complex64)
    x += 3 * np.exp(2j * np.pi * (arfcn_to_freq(50) - FC + 67.7e3) / 4e6 * np.arange(len(x)))
    assert [c for c in gsm_search(x, 4e6, FC) if c.confirmed] == []
    with pytest.raises(RuntimeError, match="60 ms"):
        gsm_search(x[:1000], 4e6, FC)


def test_short_capture_gives_bsic():
    x = on_air([(synth.BtsConfig(50), 0.2, 30000, ONE)], 4e6, 0.12)
    c, = gsm_search(x, 4e6, FC)
    assert c.bsic == 0o25 and c.confirmed


@pytest.mark.parametrize("fs", [10e6, 20e6, 30.72e6, 40e6])
def test_capture_plan_covers_the_bands(fs):
    for name, arfcns in BANDS.items():
        plan = plan_captures(arfcns, fs)
        assert [n for _, g in plan for n in g] == list(arfcns)
        for fc, g in plan:
            off = np.array([arfcn_to_freq(n) - fc for n in g])
            assert np.abs(off).max() <= 0.4101 * fs and np.abs(off).min() > 90e3
    (fc, g), = plan_captures([50], 4e6)
    assert g == [50] and fc - arfcn_to_freq(50) == pytest.approx(0.7e6)


# ------------------------------------------------------------------- CLI
def test_cli_file_json_pcap_udp(tmp_path, capsys):
    x = on_air([(synth.BtsConfig(50), 0.4, 0, ONE)], 2e6, 2.0)
    f = tmp_path / "g.cs8"
    sdr.write_iq(f, x, 2e6, FC)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(5)
    assert main(["gsm", "--file", str(f), "--json", str(tmp_path / "g.json"), "--pcap",
                 str(tmp_path / "g.pcap"), "--udp", f"127.0.0.1:{rx.getsockname()[1]}"]) == 0
    out = capsys.readouterr().out
    assert "BSIC 25" in out and "PLMN: 001-01, LAC: 4660" in out
    d, = json.loads((tmp_path / "g.json").read_text())
    assert d["ci"] == 0xABCD and d["neighbours"] == [12, 33, 77]
    p = rx.recv(200)
    rx.close()
    assert p[:4] == bytes([2, 4, 1, 0]) and p[4:6] == b"\0\x32" and len(p) == 16 + 23
    assert int.from_bytes(p[8:12], "big") % 51 == 2
    assert main(["gsm", "--file", str(f), "--arfcn", "53"]) == 1
    if TSHARK:
        t = subprocess.run([TSHARK, "-r", str(tmp_path / "g.pcap"), "-V"], capture_output=True,
                           text=True).stdout
        for n in range(1, 5):
            assert f"System Information Type {n}" in t
        assert "ARFCN: 50" in t and "0x1234" in t and "0xabcd" in t.lower()
        assert "Malformed" not in t


@pytest.mark.parametrize("ppm", [0.0, 2.0])
def test_cli_on_a_usrp(monkeypatch, capsys, ppm):
    """The whole command on a B210 whose clock is 2 ppm fast, with one
    overflow; --ppm 2 must correct both the tuning and the sample rate."""
    class B210:
        driver, hardware = "b200", "B210"
        made = []

        def __init__(self, args, channel=0, stream_args=None):
            self.args, self.ch, self.fail, self.stream = args, channel, True, None
            self.gain = self.antenna = self.bw = None
            B210.made.append(self)

        def gain_range(self):
            return 0.0, 76.0

        def set_gain(self, g, element=None):
            self.gain = g

        def set_antenna(self, a):
            self.antenna = a

        def set_stream_args(self, a):
            self.stream = a

        def set_rate(self, v):
            self.rate = v

        def set_bandwidth(self, v):
            self.bw = v

        def set_freq(self, v):
            self.freq = v

        def read(self, n):
            if self.fail:
                self.fail = False
                return np.zeros(10, np.complex64), "OVERFLOW"
            real = 1 + 2e-6
            err = (self.freq * real / tuned - 1) * 1e6
            x = on_air([(synth.BtsConfig(50), 0.2, 0, ONE)], 4e6, n / 4e6, fc=tuned,
                       clock_ppm=err)
            return x[:n], None

        def close(self):
            pass

    tuned = arfcn_to_freq(50) + 0.7e6
    monkeypatch.setattr(soapy, "Device", B210)
    monkeypatch.setattr(sdr, "uhd_images_dir", lambda: "/images")
    monkeypatch.setenv("UHD_IMAGES_DIR", "/images")
    assert main(["gsm", "--driver", "uhd", "--arfcn", "50", "--gain", "40", "--duration", "1.2",
                 "--ppm", str(ppm)]) == 0
    d, = B210.made
    assert (d.gain, d.antenna, d.bw, d.stream) == (40, "RX2", 3e6, {})
    assert d.freq == pytest.approx(tuned / (1 + ppm * 1e-6), abs=1)
    assert d.rate == pytest.approx(4e6 / (1 + ppm * 1e-6), abs=0.01)
    out = capsys.readouterr().out
    assert "001-01" in out
    got = float(re.search(r"estimated receiver clock error: (\S+) ppm", out).group(1))
    assert got == pytest.approx(2.0 - ppm, abs=0.06)

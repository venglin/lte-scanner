# lte-scanner — GSM, LTE and 5G NR cell scanner and analyzer for HackRF and USRP B210

A passive **GSM, LTE and 5G NR** downlink receiver for the HackRF One and the USRP B200/B210
(and its clones), written in pure Python
(NumPy/SciPy). It finds cells, demodulates the physical layer and decodes the broadcast
channels. It is not a full 3GPP stack.

- **5G NR (FR1):** SS/PBCH block search over whole bands (n78, n38, n28, n1, …),
  polar-coded PBCH, MIB, SSB beams with SS-RSRP, standalone vs non-standalone cells,
  and soft combining that decodes weak cells down to about −10 dB SNR. **SIB1**:
  Type0-PDCCH on CORESET#0, LDPC-coded PDSCH, PLMNs, TAC, NR cell identity, SI
  scheduling, and the carrier position and bandwidth (e.g. a 100 MHz n78 carrier).
  **SI messages** (SIB2, SIB3, …) in their SI-windows, with the SIB2 reselection
  parameters in the report and everything in full through Wireshark.
- **LTE:** cell search, MIB, PDCCH blind decoding, turbo-coded PDSCH, SIB1 (PLMN, TAC,
  Cell ID), random access responses, paging, load monitoring (PDCCH and PRB use,
  active devices, CSV time series), and live export to Wireshark.
- **GSM (2G):** scan of the 900 and 1800 MHz bands (also 850 and GSM-R), BSIC, frame
  number, System Information (PLMN, LAC, Cell ID, cell and neighbour ARFCNs), GSMTAP
  export to Wireshark, and a gapless monitor of one cell with paging and channel
  assignments (see [GSM](#gsm)).
- Built-in BTS, eNB and gNB signal generators, 143 tests, and live verification on four
  Polish operators' networks.

The 20 MHz HackRF is enough for NR too: an SS/PBCH block occupies 7.2 MHz even when
the carrier is 100 MHz wide (see [5G NR](#5g-nr)).

### 5G NR

| Part | What is implemented |
|---|---|
| Raster | synchronization raster (GSCN) and NR-ARFCN for FR1, band tables (n1, n3, n7, n8, n20, n28, n38, n40, n41, n77, n78), band scans that tune to every raster entry |
| Synchronization | PSS search over all GSCNs in a 20 MHz capture with one FFT (sub-band cut-out per GSCN and CFO hypothesis), averaging over SSB periods, SSS (1008 PCIs), fine CFO, TS 38.211 per-symbol phase compensation |
| SS/PBCH block | PBCH DMRS (SSB index, half frame), DMRS channel estimation, 15 and 30 kHz SCS, L_max 4 and 8 |
| PBCH → **MIB** | **polar code** (reliability sequence, interleavers, rate matching) with a CRC-aided successive-cancellation list decoder, 38.212 payload interleaving and scrambling; SFN, half frame, SSB index, k_SSB, CORESET#0 and search space #0, cellBarred, intraFreqReselection |
| Weak cells | all repetitions of one SSB are used together, and PBCHs from different frames are **soft-combined** (SFN and carry hypotheses); about 6 dB better than single blocks |
| Measurements | SS-RSRP per SSB index (beam), SS-SINR, CFO and receiver clock error |
| Interpretation | SIB1 present or not (k_SSB): standalone-capable vs non-standalone (EN-DC) cells |
| CORESET#0 / Type0-PDCCH | CORESET#0 and search space #0 from the MIB (38.213 Tables 13-1..13-4, 13-11), frame timing from the SSBs, monitoring occasions per SSB index, interleaved REG bundles, PDCCH DMRS, blind decoding of aggregation levels 4/8/16 |
| DCI 1_0 (SI-RNTI) | polar code with puncturing, shortening and repetition, CRC24C with RNTI mask; frequency (RIV) and time domain allocation, VRB-to-PRB interleaving, MCS, RV |
| PDSCH → **SIB1** | default time allocation table A, DMRS type 1 with additional positions, rate matching around SS/PBCH blocks, QPSK/16QAM/64QAM, TBS (38.214), **LDPC** (both base graphs, segmentation, rate matching, layered min-sum decoder), CRC16/24A |
| Weak SIB1 | PDSCH repetitions (any redundancy versions) soft-combined in the LDPC buffer; PDCCHs soft-combined over the occasions of a beam (RV differences aligned through the linearity of the code) and a decoded DCI matched in the other occasions |
| SI messages | SI-windows from the SIB1 schedule (38.331 5.2.2.3.2), searchSpaceOtherSystemInformation (monitoring slots, symbols, candidates) or every window slot, DCI 1_0 with SI indicator 1 on CORESET#0, the SIB1 pdsch-TimeDomainAllocationList, DMRS referenced to point A, PDCCH combining over windows, DCI matching and PDSCH combining per message |
| RRC (ASN.1 UPER) | **SIB1**: PLMNs (MCC-MNC), TAC, RANAC, NR cell identity, cell reservation, q-RxLevMin/q-QualMin, connection establishment failure control, SI scheduling (SIB types, periodicity, window), frequency bands, offsetToPointA, carriers per SCS (position, bandwidth), initial BWP (common search spaces and CORESET, SIB1/OSI/paging/RA search space ids, PDSCH time domain allocation list); **SystemInformation**: contained SIBs, SIB2 head (q-Hyst, priority, thresholds, q-RxLevMin, s-IntraSearchP, t-ReselectionNR) |
| Wireshark | MIB, SIB1 and SI messages to a pcap file for Wireshark's NR RRC dissector (`--pcap`) |
| Occupancy (`nrload`) | downlink PRB use from energy on the carrier's PRB grid: TDD pattern from the power envelope, noise floor from the uplink symbols, sweep of a wide carrier in 20 MHz pieces aligned by their DL/UL envelope and cyclic prefix, CSV/JSON |

### LTE

| Layer | What is implemented |
|---|---|
| Synchronization | PSS (3 Zadoff-Chu roots, CFO search), SSS (168 groups), FDD/TDD and normal/extended CP detection, frame boundary, coarse/fine CFO (PSS halves + CP), sample clock drift tracking |
| Multiple cells | iterative PSS/SSS cancellation (SIC), phantom rejection (SSS margin, common CFO, ±k·15 kHz ZC ambiguity resolution) |
| OFDM | 1.4/3/5/10/15/20 MHz (6–100 RB), CRS for 1/2/4 ports, LS channel estimation + interpolation |
| Measurements | RSRP (dBFS/RE), RSRQ, SINR on CRS, CFO and receiver clock error in ppm |
| PBCH → **MIB** | bandwidth, number of ports (CRC mask), PHICH configuration, full SFN; single-frame decoding or soft combining of 4 frames |
| PCFICH | CFI (1–3) |
| PHICH | REG allocation (needed for PDCCH; including m_i for TDD) |
| PDCCH | quadruplet de-interleaving, CCEs, blind decoding of the common search space (DCI 0/1A, 1C) for SI-/P-/RA-RNTI; optional discovery of active C-RNTIs (DCI 0/1A, 1, 2 and 2A, i.e. also TM3/TM4 traffic) and CCE load |
| Load | PRB use scheduled by the decoded downlink assignments (resource allocation types 0/1/2), uplink RBs granted by DCI 0, PRBs with PDSCH-region energy, active C-RNTIs per burst and per session |
| PDSCH | type 2 allocation (localized and distributed VRB→PRB), TBS, QPSK, SFBC transmit diversity, rate matching, **turbo decoder** (max-log-MAP), CRC24A, HARQ combining of redundancy versions |
| RRC (ASN.1 UPER) | **SIB1**: PLMN (MCC-MNC), TAC, Cell Identity (eNB ID + sector), band, cellBarred, q-RxLevMin, p-Max, SI scheduling, TDD configuration; SI messages: list of contained SIBs (full contents in Wireshark) |
| MAC | **random access responses** (RA-RNTI: timing advance → UE distance, UL grant, temporary C-RNTI); **paging** (P-RNTI, opt-in, subscriber identities always masked) |
| **Wireshark export** | every decoded transport block (MIB, SIB1, SI, RAR, paging) as MAC-LTE frames: live over UDP, into a pcap file, or piped into Wireshark; Wireshark then decodes all SIBs in full |
| Monitor | continuous capture → decode → export loop on one carrier, load time series to CSV, automatic gain reduction on clipping |
| Scanner | fast 20 MHz captures, spectrum-based carrier detection, candidate testing on the 100 kHz raster, learning the HackRF ppm error |

It also includes a built-in **eNB signal generator** (`ltescan synth`) with a channel
model (noise, CFO, clock drift, multipath), and a **gNB generator** (`ltescan.nr.synth`:
SS/PBCH bursts with beams, data around the SSB, the per-symbol phase of a real gNB, and
a SIB1 broadcast with its PDCCH and PDSCH).
The tests are built on them, and they let you run the whole chain end to end without
hardware.

### GSM

| Part | What is implemented |
|---|---|
| Raster | ARFCNs of GSM 850, E-GSM 900, GSM-R and DCS 1800; a 20 Msps capture covers 80 carriers at once |
| Synchronization | FCCH detection folded over the 51-multiframe, fine CFO from the FCCH tone, SCH timing with clock drift tracking |
| Demodulation | GMSK, least-squares channel estimate from the training sequences, 16-state max-log-MAP equalizer (5 taps) |
| SCH | BSIC (NCC, BCC) and frame number, accepted only when several SCHs agree or a BCCH block decodes |
| BCCH | convolutional code, interleaving, 40-bit Fire code parity check, soft combining of repeated messages |
| System Information | SI1 (cell ARFCNs), SI2/2bis/2ter (neighbours, all frequency list formats), SI3, SI4 (PLMN, LAC, Cell ID, access and paging parameters); other SI types by name, full contents in Wireshark |
| CCCH (`gsm-monitor`) | paging requests type 1-3 (counted by identity type, identities always removed), immediate assignments (circuit/packet, timing advance), rejects, combined and non-combined CCCH in time slot 0 |
| Monitor | continuous reception without gaps, clock drift tracking, re-acquisition after lost samples, status lines, CSV |
| Export | GSMTAP over UDP (port 4729) and pcap, JSON |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[plot,test,fast]"
```

`fast` installs numba, which compiles the Viterbi and turbo decoders (see
[Performance](#performance)). Everything also works without it, just slower.

### Receivers

`ltescan` picks the receiver by itself (`--driver auto`): an attached HackRF, otherwise
an attached USRP B200/B210. `--driver hackrf_transfer`, `soapy` or `uhd` chooses
explicitly.

#### HackRF One

`ltescan` drives the HackRF in one of two ways:

1. **`hackrf_transfer`** (default): the program from the *HackRF host tools*. On Windows
   the easiest way to get it is **radioconda** or the **PothosSDR** installer. The device
   needs the WinUSB driver (installed by those packages or by Zadig). Check with
   `hackrf_info`. `ltescan` looks for `hackrf_transfer` in this order: `--hackrf-transfer
   PATH`, the `HACKRF_TRANSFER` environment variable, `PATH`, then the usual install
   directories (`C:\Program Files\PothosSDR\bin`, `%USERPROFILE%\radioconda\Library\bin`
   and other conda prefixes, `/opt/homebrew/bin`, `/usr/local/bin`). The installers do not
   always add their directory to `PATH`.
2. **SoapySDR** (`--driver soapy`): the SoapySDR library with the SoapyHackRF module.

#### USRP B200/B210 (and clones)

The B210 is driven through the **SoapySDR C library** with the **SoapyUHD** module,
loaded with `ctypes`, so no SoapySDR or UHD Python bindings are needed (PothosSDR, for
example, ships them for Python 3.9 only). On Windows the PothosSDR installer provides
all of it: `SoapySDR.dll`, SoapyUHD, UHD and the B200 USB driver. On Linux/macOS
install SoapySDR, SoapyUHD and UHD from the distribution or conda; for Homebrew see
[B210 on macOS](#b210-on-macos-homebrew).

- **Firmware and FPGA images**: UHD loads them into the B210 on every start and cannot
  even list the device without them. `ltescan` uses `UHD_IMAGES_DIR` if set, otherwise
  the first of `C:\Program Files\PothosSDR\share\uhd\images`,
  `C:\Program Files\UHD\share\uhd\images` (the Ettus UHD installer),
  `%LOCALAPPDATA%\uhd\images`, `/usr/share/uhd/images`,
  `~/.local/share/uhd/images` that holds `usrp_b200_fw.hex`. Get them with
  `uhd_images_downloader -t b2xx`. Images of a newer UHD release worked with the UHD 4.0
  library in PothosSDR (B2xx FPGA compatibility number unchanged).
- **Options**: `--gain` is the overall RX gain, 0–76 dB (default 70 % of the range,
  53 dB); `--antenna RX2|TX/RX` (default RX2); `--channel 0|1` selects RF A or RF B;
  `--device-args` passes SoapySDR arguments, e.g. `driver=uhd,serial=...`. The monitors'
  clipping AGC lowers `--gain` the way it lowers the HackRF VGA.
- **Sample rates**: up to 40 Msps over USB 3. 15 and 20 MHz LTE cells are then captured at the
  native 30.72 Msps instead of 20 Msps, `nr --rate 40e6` sees more GSCNs per capture and
  `nrload --sweep --rate 40e6` measures a 100 MHz carrier in 4 pieces.
- **Sample format**: 16-bit samples up to 20 Msps. Above that Linux and macOS use UHD's 8-bit
  wire format (`WIRE=sc8`). Windows keeps 16 bits: `ltescan` asks for 16360-byte USB frames
  and 3834 samples per packet, so that each packet takes one USB read instead of two.
- **Up to 56 Msps on Windows** needs a UHD that reads USB in WinUSB's RAW_IO
  mode: UHD 4.11 with [this change](https://github.com/EttusResearch/uhd/pull/961) and
  libusb 1.0.30, plus SoapySDR and SoapyUHD built against it, all in one folder. Set
  `SOAPY_SDR_LIB` to that `SoapySDR.dll`; `ltescan` recognises the UHD next to it and allows
  `--rate` up to 56e6. PothosSDR stays as it is.
- **Clock**: the B210 TCXO is far better than the HackRF crystal (the test unit was off
  by about −0.9 ppm), so `--ppm` is rarely needed.
- **PPS clock correction** (`--ppm pps`): with a 1PPS signal on the external time input
  (`time_source=external`, or `gpsdo` where the FPGA image of a B210 clone puts its on-board
  GPS module; both are tried), for example from a GPS module that is not a GPSDO, `ltescan`
  measures the clock error instead of guessing it. The device time counts ticks of the
  master clock, which comes from the same TCXO as the LO, so the time latched at each PPS
  edge advances by (1 + ppm·10⁻⁶) s per second. A fit over `--pps-time` seconds (default
  10) gives the error before the first capture. Between captures the latched time is
  read again, the fit is updated over the last 60 s, and a change of 0.01 ppm or more
  retunes. A sample-rate change resets the device time (UHD changes the master clock),
  so the fit then starts over; without new edges (GPS lost) the last value is kept.
  `ltescan pps --duration 60` prints every edge interval and the fitted error, to check
  the PPS signal and the oscillator.
- **Logging**: UHD's INFO messages are hidden; `SOAPY_SDR_LOG_LEVEL=6` shows them.

##### B210 on macOS (Homebrew)

Homebrew has SoapySDR and UHD, but not SoapyUHD, so that module is built from source.
UHD 4.11.0.0 from Homebrew also lacks one header that SoapyUHD needs
(`uhd/utils/log_add_impl.hpp`); the `curl` line fetches it from the UHD sources of the
same version. In an empty directory:

```bash
brew install cmake boost soapysdr uhd

# SoapyUHD
mkdir -p inc/uhd/utils
curl -fL -o inc/uhd/utils/log_add_impl.hpp \
  https://raw.githubusercontent.com/EttusResearch/uhd/v4.11.0.0/host/include/uhd/utils/log_add_impl.hpp
git clone --branch soapy-uhd-0.4.2 https://github.com/pothosware/SoapyUHD
cmake -S SoapyUHD -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-I$PWD/inc"
cmake --build build --target uhdSupport
cp build/libuhdSupport.so "$(brew --prefix)/lib/SoapySDR/modules0.9/"
SoapySDRUtil --info                      # "Available factories" must list uhd

# firmware and FPGA images; the downloader is not on PATH and needs `requests`
python3 -m venv uhd-venv
uhd-venv/bin/pip install requests
uhd-venv/bin/python "$(brew --prefix uhd)/lib/uhd/utils/uhd_images_downloader.py" \
  -t b2xx -i ~/.local/share/uhd/images

ltescan cell --earfcn 1575 --driver uhd
```

`ltescan` finds the images in `~/.local/share/uhd/images` by itself; other UHD programs
need `UHD_IMAGES_DIR` set to it. After a Homebrew upgrade of SoapySDR or UHD to a new
version, build SoapyUHD again. The build, the module loading and the image download were
checked on Apple silicon (SoapySDR 0.9.0, UHD 4.11.0.0); reception with a B210 on macOS
has not been tested yet.

Without a receiver, every command works on IQ files (`--file`).

## Quick start

5G NR:

```bash
ltescan nr --band n78 --ppm 13 --lna 40 --vga 40     # scan a whole band
ltescan pps --driver uhd --duration 30               # USRP: clock error from the PPS input
ltescan scan --band 3 --driver uhd --ppm pps         # ... and corrected while scanning
ltescan nr --gscn 7880 --duration 0.3                # one raster entry, weak cell
ltescan nr --gscn 1902 --sib1 --pcap sib1.pcap       # + SIB1, also for Wireshark
ltescan nr --gscn 1902 --si                          # + SIB1 and the SI messages
ltescan nrload --gscn 7906 --sweep --count 0 --csv n78.csv   # downlink PRB use
ltescan nr --file n78.cs8 --sib1 --json nr.json      # offline
```

Example output of `nr --sib1` (synthetic cell with test PLMN 001-01, four beams, a
weak PDSCH that needed all 20 transmissions in 0.1 s):

```
NR cell PCI 412 (N_ID1=137, N_ID2=1) @ 3548.640 MHz, GSCN 7880, SSB ARFCN 636576, band n78
------------------------------------------------------------------------------------------
SSB: SCS 30 kHz, L_max 8, blocks received: 19, SS-RSRP per SSB index [dBFS]: #0 -19.2, #1 -23.2, #2 -26.9, #3 -25.3
Sync: PSS metric 0.23, SSS margin 2.28, DMRS margin 2.56
CFO: +1261 Hz, receiver clock error ~ +0.36 ppm
SS-RSRP: -19.2 dBFS/RE, SS-SINR: 0.9 dB
MIB: SFN 526, half frame 0, SSB index 0, subCarrierSpacingCommon 30 kHz, dmrs-TypeA-Position pos2
     k_SSB 8, controlResourceSetZero 11, searchSpaceZero 4, cellBarred: notBarred, intraFreqReselection: allowed
SIB1: scheduled (CORESET#0 present) - standalone-capable cell
SIB1: decoded from 20 transmission(s), soft-combined (RV 0/1/2/3), PDSCH SINR 0.9 dB
     CORESET#0: 48 RB x 1 symbol(s), 30 kHz, 3539.880-3557.160 MHz; search space #0: O = 5 ms, M = 1
     PDSCH: DCI 1_0 SI-RNTI x20 (AL 8), MCS 4 QPSK, 30 PRB, symbols 2-13 (mapping A), TBS 2024 bits
     PLMN 001-01: TAC 291 (0x000123), NR cell identity 11255809 (0x000ABC001)
     Cell selection: q-RxLevMin -128 dBm
     SI scheduling: SIB2+SIB3 every 16 frames; window 10 slots
     Carrier: band n78, point A 3501.000 MHz; 273 PRB x 30 kHz (100 MHz channel), centre 3550.140 MHz
```

LTE:

```bash
ltescan bands                         # supported bands and EARFCN ranges
ltescan earfcn 1575 6300 2655M        # EARFCN <-> frequency

# band scan (e.g. the bands used in Poland: 1, 3, 7, 8, 20, 28, 38)
ltescan scan --band 3 --band 20 --json scan.json --plot spectrum.png

# scan known carriers (+ SIB1: PLMN, TAC, Cell ID)
ltescan scan --earfcn 1575 --earfcn 6300 --sib

# detailed analysis of one carrier
ltescan cell --earfcn 1575 --rnti --dci 20 --plot plots --json cell.json

# record IQ and analyze offline later
ltescan record --earfcn 1575 --rate 15.36e6 --duration 0.2 --out b3.cs8
ltescan cell --file b3.cs8

# follow one carrier and stream everything to Wireshark (see below)
ltescan monitor --earfcn 1575 --paging --rnti --pcap - | wireshark -k -i -
```

Without hardware:

```bash
ltescan synth --out test.cs8 --nrb 50 --pci 260 --ports 2 --snr 10 --cfo 23e3 --rate 15.36e6
ltescan cell --file test.cs8 --rnti --dci 6 --plot plots
```

Example output of `cell`:

```
Cell PCI 260 (N_ID1=86, N_ID2=2) @ 1842.500 MHz, EARFCN 1575, band 3
Duplex: FDD, CP: normal
Sync: PSS metric 0.98 (PMR 133), SSS metric 1.00 (margin 2.07)
CFO: +22976 Hz, receiver clock error ~ -12.47 ppm
RSRP: -36.9 dBFS/RE, RSRQ: -8.0 dB, SINR(CRS): 25.9 dB
MIB: bandwidth 10 MHz (50 RB), CRS ports: 2, PHICH: normal, Ng=1/2, SFN=0
Analyzed 118 subframes; CFI2: 118; PDCCH CCE load ~ 16%
SIB1:
  PLMN: 260-03
  TAC: 6699 (0x1a2b)
  Cell Identity: 3160327 (eNB 12345, sector 7)
  Band (freqBandIndicator): 3
  ...
  SI-1: every 16 frames: SIB2
  SI-2: every 32 frames: SIB3, SIB5
Active C-RNTIs (2): 0x1234x118, 0x4321x118
```

GSM:

```bash
ltescan gsm --band 900 --band 1800                   # whole bands
ltescan gsm --band 900 -v --json gsm.json            # full report of every cell
ltescan gsm --arfcn 50 --pcap bcch.pcap              # one carrier
ltescan gsm --band 900 --driver uhd --ppm pps        # USRP, clock from a PPS input
ltescan gsm-monitor --arfcn 50 --udp                 # follow one cell, live to Wireshark
```

### Practical HackRF tips

- **Gain**: start with `--lna 24 --vga 20`. `record` warns about clipping. A signal that
  is too strong (e.g. close to a base station) saturates the 8-bit ADC; one that is too
  weak does not pass the PSS threshold. In the live tests 800/900 MHz worked with
  `--lna 24 --vga 20` (the defaults clipped), while 1.8–2.6 GHz needed
  `--lna 40 --vga 30 --amp`.
- **Check the RF amplifier**: the HackRF's RF amplifier is easily damaged (static, a
  strong signal at the input). A dead amplifier does not just stop amplifying, it
  attenuates: compare `ltescan cell` on a known cell with and without `--amp`. With a
  working amplifier RSRP rises by about 14 dB; on the test unit it dropped by 14 dB,
  so all later live tests ran without `--amp` (`--lna 40 --vga 40` for 3.5 GHz).
- **Weak carriers**: if the spectrum shows a carrier but `scan` does not test it, lower
  the spectral edge threshold, e.g. `--thresh 4`, or use `--exhaustive`.
- **Clock**: the HackRF One crystal has a ±20 ppm tolerance, i.e. up to ±52 kHz at
  2.6 GHz. The default CFO search range is 20 ppm of the carrier frequency. The report
  gives the estimated clock error. Pass it later as `--ppm` (tuning correction) or
  `--ppm-hint` (narrower search) to make scans faster and more sensitive.
- **Sample rate**: `cell` uses 15.36 Msps by default, which is enough for cells up to
  10 MHz. When the MIB shows 15/20 MHz, the capture is repeated automatically at
  20 Msps (the HackRF maximum). A 20 MHz cell occupies 18 MHz, so the outermost
  subcarriers sit on the filter slope. PDCCH usually still decodes, because it is spread
  over the whole band and protected by a convolutional code.
- **Antenna**: an omnidirectional antenna for the LTE bands. The telescopic antenna that
  ships with the HackRF works where coverage is good.

## Wireshark

Decoded transport blocks are exported in Wireshark's *MAC-LTE* format (the one srsRAN
and OpenAirInterface use). Wireshark dissects the MAC layer and hands BCH, BCCH and
PCCH payloads to its LTE RRC dissector, so SIB2, SIB3, SIB5 and every other SIB are
decoded in full: RACH and paging configuration, reference signal power, reselection
thresholds and priorities, inter-frequency neighbours, and so on.

| Option | Use |
|---|---|
| `--pcap FILE` | write a pcap file; open it in Wireshark, no settings needed |
| `--pcap -` | pcap to stdout for live viewing: `... --pcap - \| wireshark -k -i -` |
| `--udp [HOST:PORT]` | send UDP datagrams (default `127.0.0.1:5847`). In Wireshark capture on the loopback adapter and enable the `mac_lte_udp` heuristic (Analyze → Enabled Protocols) |
| `--paging` | also decode paging. S-TMSI and IMSI digits are always zeroed before export; record counts, CS/PS domain and the systemInfoModification/ETWS flags are kept |
| `--no-rar` | do not decode random access responses |

With `--pcap -` all text output goes to stderr, so stdout carries only the pcap stream.
For NR, `ltescan nr --sib1 --pcap FILE` (or `--si`) writes the MIB, SIB1 and SI
messages of every cell as NR RRC messages (BCCH-BCH and BCCH-DL-SCH), which Wireshark
decodes in full, including the parts the built-in report does not show
(servingCellConfigCommon, TDD pattern, timers, barring, SIB3 neighbours, SIB4/SIB5
inter-frequency and LTE carriers).
On Windows give Wireshark's full path if it is not on `PATH`:
`... --pcap - | "C:\Program Files\Wireshark\Wireshark.exe" -k -i -`.

The options work with `cell` (one capture) and `monitor`. `monitor` repeats short
captures (`--burst`, default 0.2 s) and prints one status line per burst:

```
21:08:31 burst 4: PCI 112 SFN 1010 RSRP  -50.5 dBFS SINR  10.3 dB CFI 2 CCE  61% | SI 25 RAR 0 PCH 17 C-RNTI 6 | PRB DL  48% UL  2.4 RB/sf
```

`monitor` is not continuous reception. Each burst is captured, then decoded, so there
are gaps between bursts (about 3 s per cycle for a 0.3 s burst with HackRF, mostly
`hackrf_transfer` start-up and decoding).

## GSM

`ltescan gsm` finds GSM cells by their BCCH carriers and decodes what they broadcast:

```
ARFCN     MHz Band BSIC RX dBFS SNR dB  CFO Hz  PLMN / LAC / CI
   12   937.4  900 25     -39.8   15.8    -145  001-01 / 4660 / 43981
   77   950.4  900 31     -58.2    1.4    -139  001-01 / 4660 / 43982
```

- **Capture length**: 2 s by default. The BCCH sends one message per 235 ms and repeats
  its cycle after 1.88 s, so 2 s hold every message at least once. 0.12 s is enough for
  the BSIC alone. At 20 Msps the 900 MHz band takes 3 captures and 1800 MHz takes 5; the
  analysis of one takes about a second.
- **Receivers**: HackRF and USRP B200/B210 work the same way as for LTE and NR
  (`--driver`, `--gain`, `--ppm`, `--ppm pps`). With a B210 `--rate 40e6` needs fewer
  captures; if the USB link overflows in a 2 s capture, use a lower `--rate`. A single
  `--arfcn` is captured at 4 Msps through a narrow filter, which also helps the HackRF's
  8-bit ADC when strong carriers are near.
- **Clock error**: the carriers of a BTS are accurate to 0.05 ppm, so the printed
  "estimated receiver clock error" can be used as `--ppm` for LTE and NR as well.
- **SNR** of strong cells saturates near 20-24 dB, the accuracy of the linear GMSK model.
- **Wireshark**: `--udp` sends GSMTAP to 127.0.0.1:4729, which Wireshark decodes without
  any settings (capture on loopback); `--pcap FILE` or `--pcap -` works as for LTE. The
  GSMTAP signal level field holds dBFS, not dBm.
- **Scope**: FCCH, SCH, BCCH and (in the monitor) the CCCH. Dedicated and traffic
  channels are not decoded.

### GSM monitor

`ltescan gsm` is a one-shot scan. `ltescan gsm-monitor --arfcn N` stays on one cell and
sends every message as soon as it is received:

```
13:03:56 FN 1487855 RX  -26.8 dBFS SNR  22.5 dB | BCCH 8/8 CCCH 77/77 load  42% | paging 13 (TMSI 15, IMSI 0) | assignments CS 0 PS 2, TA 3-3
```

- Unlike the LTE `monitor` it has **no gaps**: one carrier needs only 4 Msps, and
  decoding takes a fraction of real time. "BCCH 8/8 CCCH 77/77" are the decoded and the
  transmitted blocks of the interval; *load* is the share of CCCH blocks that carry a
  message.
- **Identities**: TMSIs and IMSIs in paging requests are zeroed before anything is
  counted or exported, and the rest octets (which may hold a TLLI) are replaced by
  padding. Messages of unknown type are zeroed and not exported.
- *CS* assignments are signalling or voice channels, *PS* GPRS/EDGE. TA is the timing
  advance of the phone, 554 m per step.
- `--interval` sets the time per status line, `--csv FILE` logs the same numbers,
  `--idle` also exports empty blocks, `--bsic` picks one of several cells on the ARFCN.
- The gain is lowered before the start when the signal clips and then stays fixed. After
  lost samples (USB overflow) the cell is acquired again within about a second.
- With `--ppm pps` the clock error is measured once at the start; later drift is
  followed by the receiver itself.
- On Windows `hackrf_transfer` cannot stream to a pipe, so the monitor falls back to 2 s
  captures with gaps; `--driver soapy` is gapless there too.
- CCCHs on time slots 2, 4 and 6 (CCCH-CONF 2, 4, 6) are not received.

## 5G NR

`ltescan nr` finds NR cells (FR1) by their SS/PBCH blocks and decodes the MIB (with
`--sib1` also SIB1, see [SIB1](#sib1)):

```
ltescan nr --band n78                # whole band, one 20 Msps capture per ~9 MHz
ltescan nr --freq 3650               # every raster entry (GSCN) inside one capture
ltescan nr --gscn 7880               # one raster entry
ltescan nr --arfcn 643296            # SSB ARFCN (absoluteFrequencySSB from RRC)
ltescan nr --file n78.cs8 --json nr.json
```

Known bands: n1, n3, n7, n8, n20, n28, n38, n40, n41, n77, n78. A 100 MHz n78 carrier
is far wider than the HackRF's 20 MHz, but that does not matter here: the SS/PBCH block
occupies only 20 RB (7.2 MHz at 30 kHz) at one raster position inside the carrier, and
the band scan tunes to every raster position in turn. The SSB subcarrier
spacing comes from the band (`--scs 15|30` overrides it, e.g. for n38/n41 which allow
both). The default capture is 45 ms, two SSB periods of 20 ms. Cells that send SSBs
less often (NSA cells may use up to 160 ms) need a longer `--duration`.

**Weak cells: capture longer.** Every SSB index of a cell repeats each period, and the
receiver uses all repetitions in the capture (a "track"): the PSS correlation is
averaged over periods, SSS and DMRS are decided on the sum, and when no single PBCH
decodes the PBCHs are soft-combined. On synthetic signals, with `--duration 0.2` (ten
blocks per beam) the MIB decodes down to about −10 dB SNR per resource element, against
about −4 dB from single blocks. `--duration 0.3` was enough to decode a weak n78 cell in
every attempt; analysing a 0.3 s capture of one GSCN takes a few seconds.

Per cell the report shows PCI, SSB frequency, GSCN and ARFCN, the SSB indices (beams)
received with their SS-RSRP, SS-SINR, frequency offset, and the MIB: SFN, half frame,
SSB index, subCarrierSpacingCommon, k_SSB, controlResourceSetZero, searchSpaceZero,
dmrs-TypeA-Position, cellBarred and intraFreqReselection. k_SSB tells whether the SSB
has a CORESET#0 for SIB1. Without one (k_SSB = 31) the cell is typically a
non-standalone (EN-DC) cell anchored on LTE.

How it works:

1. **PSS search.** One FFT of the whole capture; for every GSCN and frequency-offset
   hypothesis the PSS sub-band is cut out of that spectrum (ideal decimation) and
   correlated with the three PSS m-sequences by a small IFFT.
   With two or more periods in the capture the correlation is also averaged over
   periods (20 ms), and each averaged peak becomes a track of one block per period.
2. **SSS and SSB index.** Each block is cut out of the full-rate signal, shifted to
   baseband and resampled to 512 × SCS. The CFO is refined on the PSS halves summed
   over the track (data around the SSB filtered out). The per-symbol phase of
   TS 38.211 5.4 is removed: a gNB restarts the upconversion phase at every symbol, so
   a receiver mixing the SSB to baseband sees −2π·f_SSB·t_l per symbol. Not removing it
   looks like a CFO between symbols only, and can make the PSS and SSS channel
   estimates cancel (at 3610.56 MHz neighbouring symbols differ by 90°). The SSS
   (equalized with the smoothed PSS channel) gives N_ID1 and the PBCH DMRS (8
   hypotheses, coherent on the PSS/SSS channel) the 3 LSBs of the SSB index, both
   decided on the sum over the track.
3. **PBCH.** DMRS channel estimate averaged over the three PBCH symbols and smoothed
   (wider at low SNR), equalization, descrambling, repetition combining, polar SCL
   decoding (list 8, CRC24C) and the 38.212 payload de-interleaving/descrambling give
   the MIB. Below 3 GHz both L_max = 4 and 8 interpretations are tried where the band
   allows them.
4. **Soft combining.** Between blocks of one SSB index only the SFN, the half-frame bit
   and the 38.212 scrambling that depends on them change. The coding is linear, so for
   each hypothesis of the first block's SFN mod 16 and half frame (and, past a 16-frame
   boundary, the carry into the MIB's SFN bits) the coded-bit difference is known and
   the soft bits can be aligned and added. Hypotheses are ranked by how coherently
   they add up, the best are decoded, and the CRC plus the SFN consistency decide. With
   a weak SSS, the next best cell ids are tried as well.

### SIB1

`--sib1` also decodes SIB1 of every cell whose MIB announces a CORESET#0. CORESET#0 is
the initial downlink bandwidth part: 24, 48 or 96 RBs, at most 17.28 MHz, so it fits in
one 20 Msps capture. Live, `nr` therefore makes one more capture per cell, centred on
its CORESET#0 (`--sib1-duration`, default 0.2 s); with `--file` the recording must
contain it (the report says where to tune if it does not).

5. **Type0-PDCCH.** CORESET#0 (size, symbols, offset from the SSB with k_SSB in 15 kHz
   units) and search space #0 (O, M, first symbol) come from the MIB fields through the
   tables of 38.213 clause 13. The SSBs give the frame timing: a straight line fitted
   to the PSS positions of all received blocks with a known SSB index, and the SFN from
   the MIB. For every SSB index the two monitoring slots n0, n0 + 1 of the frames with
   the right SFN parity are demodulated over CORESET#0 (with the 38.211 per-symbol
   phase at the CORESET centre) and the candidates of aggregation levels 4, 8 and 16
   (interleaved REG bundles, n_shift = PCI) are blind-decoded: PDCCH DMRS channel
   estimate per REG bundle, descrambling, polar decoding with rate recovery for
   puncturing/shortening/repetition and the CRC masked with SI-RNTI.
6. **PDSCH.** DCI 1_0 gives the allocation: RIV (type 1, relative to CORESET#0),
   default time domain table A, VRB-to-PRB interleaving, MCS (64QAM table) and RV.
   The DMRS (type 1, port 1000, front-loaded plus the pos2 additional positions, no
   data in DMRS symbols, 3 dB boosted) gives the channel; PRBs that carry an SS/PBCH
   block in the same symbols are skipped. Subcarriers whose power is far above their
   neighbours' (receiver spurs: a live HackRF capture had a strong comb on every 4th
   subcarrier) are treated as erasures; their confident, repeatable wrong soft bits
   would otherwise survive any amount of combining. After demapping and descrambling (SI-RNTI)
   the LDPC chain of 38.212 (base graph selection, code block segmentation, filler
   bits, rate recovery per RV, layered normalised min-sum decoding with a parity check)
   and the transport block CRC give the BCCH-DL-SCH message.
7. **Repetitions.** SIB1 is repeated (typically every 20 ms, on every beam) with varying
   redundancy versions. If no single transmission decodes, all transmissions of the
   same transport block are added in the LDPC circular buffer. For cells too weak for
   a single PDCCH, the occasions of one beam are soft-combined as well: same CCEs and
   scrambling each period, a phase slope (timing) and common phase fitted to the DMRS
   per occasion, the channel response averaged, and the RV difference between
   occasions (a known codeword difference, the code and CRC being linear) chosen by
   correlation. Once one DCI is known it is also found in the other occasions by
   correlating with its four possible codewords, far below the decoding threshold.
8. **RRC.** The SIB1 is parsed (ASN.1 UPER) up to frequencyInfoDL. With offsetToPointA
   and the SCS-specific carrier list this gives point A and the actual carrier:
   position, number of PRBs and the channel bandwidth.

### SI messages

`--si` (implies `--sib1`) also receives the SI messages that SIB1 schedules. SI message
n (its position in schedulingInfoList) is sent in an SI-window of si-WindowLength slots
that starts in the frame with SFN mod T = ⌊x/N⌋, slot x mod N, where x = (n − 1) ·
si-WindowLength, T is its si-Periodicity and N the number of slots per frame. Live,
one more capture covers the longest period (`--si-max-duration`, default 1 s; e.g.
340 ms for a 320 ms period). When SIB1 names a searchSpaceOtherSystemInformation, only
its monitoring slots and symbols (with its candidate numbers) are searched; otherwise
every slot of the window, until a DCI shows up (later windows then only at the same
window slots). The PDCCH is DCI 1_0 with SI-RNTI and SI indicator 1 on CORESET#0. Two
rules differ from SIB1 (Type0 CSS): the time domain allocation comes from SIB1's
pdsch-TimeDomainAllocationList when present, and the PDSCH DMRS sequence starts at
common RB 0 (point A, known from SIB1) instead of at CORESET#0. The transmissions of a
message are matched and soft-combined like SIB1. The report lists the SIBs of each message (from the SIB1
mapping, checked against the first element) and the head of SIB2. SIBs are not open
types in the SystemInformation encoding, so listing the rest needs a full parser of
every SIB: Wireshark does that from the `--pcap` export.

SI messages in a search space on another CORESET (`commonControlResourceSet`) are not
received; the cells seen so far use CORESET#0.

On synthetic signals a SIB1 with MCS 2 decoded from a single transmission at 1 dB
PDSCH SINR, and with PDCCH and PDSCH combining over 0.3 s at −8 dB. Live, `--sib1`
adds about 6 s per cell (capture, SSB search, decoding).

### Downlink occupancy (`nrload`)

NR has no cell-specific reference signal and the user DCIs (format 1_1) cannot be
decoded without each phone's RRC configuration, so `nrload` measures occupancy from
energy instead:

```
ltescan nrload --gscn 7906                       # the 20 MHz around the cell's SSB
ltescan nrload --gscn 7906 --sweep --count 0     # the whole carrier, in rounds
ltescan nrload --file n78.cs8 --gscn 7906 --json prb.json
```

1. The cell is found by its SSB; SIB1 gives the carrier (point A, number of PRBs,
   SCS), so measurements use the carrier's own PRB grid. Without SIB1 (NSA cells)
   the grid of the SSB is used.
2. Every symbol of whole frames is demodulated (frame timing from the SSBs) and the
   power of each PRB is the median of its 12 subcarriers, which ignores the receiver's
   DC and narrowband spurs.
3. The TDD pattern comes from the power of every symbol of the frame averaged over
   frames: the uplink symbols carry almost nothing at a receiver away from the phones.
   They give the noise floor of each PRB. Without visible uplink gaps (FDD, or a cell
   too weak to show them) the floor is the quietest tenth of the slots.
4. A PRB of a downlink slot counts as used when its power over the slot's PDSCH
   symbols (from symbol 2, after the control region) is 1.1 dB above the floor, and
   not less than 15 dB below the slot's strongest PRBs: a strong cell's transmitter
   noise leaks into its empty PRBs about 25-30 dB below its PDSCH.
5. `--sweep` measures the rest of a wide carrier in 20 MHz pieces. They contain no SSB,
   so each piece is aligned by correlating its downlink/uplink envelope with the
   pattern measured at the SSB (the pattern repeats every 5 or 10 ms, which is all
   the alignment needs), then to the sample by the cyclic prefix. A timing error
   beyond the CP would leak every symbol into its neighbours and look like load.

On synthetic signals (random PRB load per slot, TDD, multipath) the measured use is
within a few percent of the true one, the SSB's own PRBs included (about 2-4 % of an
idle cell).

What it measures, live:

- **Massive-MIMO n78 cells** steer their PDSCH at the phones. A receiver elsewhere sees
  the broadcast part (SSB, SIB1, the PDCCH region) but hardly any user data: at the
  test location the n78 carrier showed downlink and uplink symbols within 0.2 dB of
  each other outside the SIB1 slots, and `nrload` reports a few percent. For such
  cells the result is a lower bound.
- **Energy is energy**: other cells on the same carrier heard at the antenna count as
  well. On a strong n28 test cell, slots without PDSCH sat a few dB above the thermal
  floor; with heavy load the measured use matched the upper mode of the PRB levels
  (82 % vs 84 %), with light load it overestimated (40 % vs about 25 %).
- Weak cells near 0 dB SINR give unstable TDD patterns from round to round.

## How it works (LTE)

```
IQ (HackRF / file)
 └─ resample to 1.92 Msps (central 6 RB)
     ├─ PSS: correlation with 3 templates × CFO grid, accumulated every 5 ms
     │     → CFO hypotheses ±k·15 kHz (ZC ambiguity) resolved by the SSS
     ├─ fine CFO: phase between the PSS halves, then CP correlation
     ├─ SSS: equalized with the PSS channel, 336 candidates × {FDD,TDD}×{normal,ext CP}
     │     → PCI, frame boundary; SIC and a new search for weaker cells
     └─ PBCH: CRS → channel estimate, SFBC, descrambling (Gold, c_init=PCI),
           rate de-matching, tail-biting Viterbi (wrap-around),
           CRC16 with the port mask → MIB
 └─ resample to the cell's rate (e.g. 15.36 Msps for 50 RB)
     ├─ PSS tracking every 5 ms → linear regression of position (sample clock drift)
     └─ per subframe: FFT → CRS/channel → PCFICH (CFI) → PDCCH:
           REGs (minus PCFICH/PHICH) → undo quadruplet cyclic shift and interleaving
           → CCEs → blind decoding (Viterbi + CRC16 XOR RNTI)
           → DCI 1A/1C for SI-RNTI → PDSCH: VRB→PRB, RE mapping (excluding CRS,
           PBCH, PSS/SSS and the control region), SFBC, descrambling, turbo, CRC24A
           → ASN.1 UPER → SIB1 / SI
```

C-RNTI discovery decodes every CCE position at every aggregation level, with every
DCI size the cell can use (0/1A, 1, and 2/2A with 2 or 4 ports). The RNTI is derived
from the CRC remainder, so "every" position matches some RNTI. Genuine candidates are
separated from noise in four steps:

- re-encoding the decoded bits and measuring the |LLR|-weighted agreement with the
  received soft bits (random data reaches at most ~0.95 / 0.83 / 0.73 / 0.67 for
  aggregation levels 1/2/4/8); of the sizes that pass at one position the most
  consistent wins;
- resolving the real aggregation level: a DCI sent on 2, 4 or 8 CCEs also decodes from
  its first CCE alone, and its remaining CCEs decoded on their own give a wrong RNTI
  that repeats as long as the DCI does. The remaining CCEs are therefore compared with
  the re-encoded codeword and, if they carry it, marked as used;
- an eNB only places a C-RNTI's DCIs in that UE's search space (36.213 9.1.1; DCI 0/1A
  also in the common one), so only such hits count;
- the report lists RNTIs seen at least twice in a burst.

**Load and number of devices.** `cell --rnti` and `monitor --rnti` report:

- the CCE load of the PDCCH;
- the share of PRBs scheduled by the decoded downlink DCIs (SI/P/RA-RNTI and C-RNTIs
  that pass the checks above) and the uplink RBs granted per subframe. DCIs that do
  not decode (weak, aggregation level 1 at low SINR) are missed, so this is a lower
  bound; on a live 5 MHz cell it followed the CCE load closely;
- the number of active C-RNTIs per burst and over the session. A C-RNTI belongs to one
  device in RRC_CONNECTED; idle devices are invisible (only paging, for the whole
  tracking area), a device that reconnects gets a new C-RNTI, and the bursts have gaps.
  So these are devices with traffic in the observation windows, not subscribers;
- in JSON/CSV also the share of PRBs whose PDSCH region carries energy above the CRS
  noise and interference level. It needs no decoding but counts the neighbours'
  traffic as well, so in an interference-limited cell it overestimates.

`monitor --csv FILE` appends one line per burst (time, PCI, SFN, RSRP, SINR, CFI, CCE
load, PRB use, uplink RBs, C-RNTIs: in the burst, new, distinct so far, SI/RAR/paging
counts) for plotting or long-term logging. A live example (5 MHz cell, 20 bursts of
0.3 s, about one minute): 2–14 C-RNTIs per burst, most of them seen again in later
bursts, 81 distinct in the minute, CCE load 23–59 %, downlink PRB use 22–75 %.

`monitor` lowers the VGA gain by 6 dB when a burst clips (clipping breaks the
synchronisation) and follows one cell: if it is not among the strongest detections of a
burst, the search is repeated around its last frequency offset.

Weaker cells found after interference cancellation whose MIB cannot be decoded are
listed in one line as unconfirmed (they can be residues of the strongest cell); `--all`
prints full reports for them.

## Performance

Profiling a 15 MHz cell showed where the time goes. With numba (the `fast` extra), per
subframe of signal:

| | NumPy only | with numba |
|---|---|---|
| without C-RNTI discovery | 9.1 ms | 4.3 ms |
| with C-RNTI discovery | 23.3 ms | 5.7 ms |

C-RNTI discovery now also tries the format 2/2A sizes; on a 5 MHz cell with numba it
takes 2.9 ms per subframe (1.9 ms without discovery).

Without numba, Viterbi decoding of hundreds of PDCCH candidates dominated. The rest is
interpreter overhead spread over many small operations (channel estimation, REG
gathering, small FFTs).

**A GPU would not help here.** Each work item is tiny (a Viterbi run over 72–288 soft
bits, FFTs of 128–2048 points) and the trellis recursions are strictly sequential. Kernel
launch and transfer latency would exceed the actual computation. A GPU only pays off for
large batches, for example decoding all PDCCH candidates of many subframes at once or
correlating PSS over every raster point of a wide scan. Real-time operation (1 ms per
subframe) would need the remaining per-subframe Python code to move into compiled code.

## Layout

```
ltescan/
  params.py     numerology, bands, EARFCN, TDD configurations
  sequences.py  Gold sequence, PSS, SSS, CRS
  ofdm.py       OFDM (de)modulation, CP
  dsp.py        resampling, mixing, PSD
  sync.py       cell search: PSS/SSS/CFO/SIC
  chest.py      channel estimation, RSRP/RSRQ/SINR
  mimo.py       SFBC (2 and 4 ports)
  coding.py     CRC, convolutional code + Viterbi, sub-block interleaver, rate matching
  turbo.py      turbo code (QPP), max-log-MAP decoder, rate matching, HARQ buffer
  pbch.py       PBCH/MIB
  control.py    REGs, PCFICH, PHICH, PDCCH, search spaces
  dci.py        DCI formats 0/1A/1C/1, RIV
  pdsch.py      TBS, VRB→PRB, RE mapping, PDSCH decoding
  rrc.py        ASN.1 UPER: SIB1, SystemInformation
  receiver.py   receiver: MIB → PDCCH → SIB, statistics
  scanner.py    band scanner
  sdr.py        receivers: HackRF (hackrf_transfer / SoapySDR), USRP B2xx (SoapyUHD);
                IQ files (.cs8/.cs16/.cf32/.npy)
  soapy.py      ctypes binding to the SoapySDR C API (no Python bindings needed)
  synth.py      eNB signal generator + channel model
  report.py     text/JSON reports, plots
  mac.py        MAC RAR parsing, paging parsing and identity masking
  export.py     MAC-LTE framing, UDP and pcap sinks for Wireshark
  _jit.py       optional numba kernels (Viterbi, turbo max-log-MAP)
  cli.py        command-line interface
  nr/           5G NR
    params.py   GSCN / NR-ARFCN raster, bands, L_max
    polar.py    polar code: reliability sequence, interleavers, encoder, SCL decoder
    pbch.py     PSS/SSS/DMRS, SSB layout, PBCH payload coding, MIB
    search.py   SS/PBCH block search, demodulation, MIB decoding
    pdcch.py    CORESET#0, search space #0, PDCCH mapping and DMRS, DCI 1_0 (SI-RNTI)
    pdsch.py    time/frequency allocation, DMRS, MCS, TBS, QAM (de)mapping
    ldpc.py     LDPC: segmentation, encoder, rate matching, min-sum decoder
    ldpc_tables.py  base graphs BG1/BG2
    sib1.py     SIB1 and SI receiver: frame timing, occasions, SI-windows, combining
    rrc.py      ASN.1 UPER: NR SIB1, SystemInformation, SIB2 head
    load.py     downlink occupancy from energy: TDD pattern, alignment, PRB use
    synth.py    gNB generator: SSB bursts, SIB1 and SI messages (PDCCH + PDSCH)
    report.py   NR text/JSON reports
  gsm/          GSM
    params.py   ARFCN raster, bands, TDMA numerology
    coding.py   SCH and BCCH channel coding (convolutional, Fire code, interleaving)
    modem.py    GMSK bursts, training sequences, channel estimation, equalizer
    search.py   channelizer, FCCH search, SCH and BCCH reception, capture plan
    si.py       System Information messages, frequency lists
    ccch.py     paging and assignment messages, removal of identities
    monitor.py  continuous tracking of one cell, BCCH + CCCH
    synth.py    BTS generator
    report.py   GSM text/JSON reports
tests/          143 tests (unit, end-to-end on synthetic signals, Wireshark dissection,
                SDR layer with a fake SoapySDR device)
```

Tests: `pytest -q` (1–2 min). The Wireshark tests run when `tshark` is installed.

## Verification and limitations

**Verified independently:**

- the CRC16 check value;
- the turbo QPP tables: srsRAN sources plus a check that each of the 188 entries is a
  permutation;
- the TBS columns for N_PRB = 2/3 (srsRAN);
- NR: the polar reliability sequence, the input and sub-block interleavers, the PBCH
  payload interleaver G and the PBCH payload scrambling rules (srsRAN);
- NR: the LDPC base graphs (two independent sources, srsRAN and Sionna, identical),
  the CORESET#0 and search space #0 tables, the DCI 1_0 SI-RNTI fields, the polar
  puncturing/shortening rules and the SIB1 ASN.1 structure (srsRAN);
- DCI sizes for all bandwidths;
- EARFCN conversions.

- GSM: the frequency list formats (bit map 0, 1024/512/256/128 range, variable bit map)
  against Wireshark's decoder, with random contents.

**Tested on synthetic signals:**

- all bandwidths, 1/2/4 ports, FDD and TDD, both CP lengths;
- DCI 1A and 1C, localized and distributed allocation;
- SNR down to −8 dB, CFO ±40 kHz, drift ±20 ppm, multipath;
- non-native sample rates (10–20 Msps);
- two cells on one carrier (neighbor 26 dB weaker);
- a random sweep of 50 configurations, all correct, no phantom cells;
- a band scan through a fake `hackrf_transfer`.

**Tested on live networks** (HackRF One, Poland):

- cells of four operators found and decoded up to SIB1 in bands 3, 7, 8 and 20;
- 5, 10, 15 and 20 MHz carriers, 2 and 4 CRS ports, PHICH Ng=1, DCI 1A for SIB1,
  multi-PLMN SIB1 (network sharing), SI messages;
- random access responses and paging, exported to Wireshark and decoded there
  (SIB2, SIB3, SIB5, paging records);
- a 20 MHz cell decoded from a 20 Msps capture;
- co-channel cells resolved on the same carrier;
- the receiver clock error (here +13 ppm) estimated and then corrected with `--ppm`;
- 5G NR: MIB decoded from a non-standalone TDD cell in n38 (30 kHz SSB, k_SSB = 31),
  from two SSBs with CORESET#0 in n28 (15 kHz, L_max = 4) and from an n78 cell
  (100 MHz TDD carrier, 4 beams). The n78 cell is weak at the test location (no working
  RF amplifier, SS-SINR around −4 dB) and decodes reliably only with soft combining over
  a 0.3 s capture;
- the 38.211 per-symbol phase: without compensation the live cells showed a 180°
  PSS→SSS phase and inconsistent CFOs; with it the NR CFOs agree with LTE (≈ 0 ppm
  after `--ppm`);
- 5G NR SIB1 decoded from two n28 carriers (15 kHz, CORESET#0 of 24 RB × 2 symbols,
  MCS 0, a 5 MHz and a 10 MHz carrier, one of them shared by two PLMNs), and from a
  standalone n78 cell of another operator (30 kHz, 100 MHz carrier) at about −3 dB
  PDSCH SINR, together with its two SI messages (SIB2+SIB4 and SIB5: a type A
  allocation from the SIB1 list, search space 8 on CORESET#0). Exported with `--pcap`,
  all of them are decoded by Wireshark's NR RRC dissector without errors and with the
  same values as the built-in report (SIB4 lists the NR inter-frequency carriers,
  SIB5 the LTE ones). The weak barred n78 cell shows no Type0-PDCCH even after
  combining; it probably does not broadcast SIB1.

- GSM (HackRF): BCCH carriers of four operators in the 900 and 1800 MHz bands, down to
  about 2 dB SNR for the complete System Information; exported messages dissected by
  Wireshark without errors. `gsm-monitor` received every BCCH and
  CCCH block of a strong cell through both HackRF drivers. GSM on a USRP is tested only
  with a fake device so far.

Parts of the specification that the live tests did not exercise are checked only
against the built-in generator, which shares the receiver's reading of the
specification:

- LTE TDD (at the test location band 38 carries only NR);
- NR L_max = 64 (FR2, not supported);
- extended PHICH duration and extended CP;
- distributed VRB allocation and DCI 1C;
- PDSCH RE exclusions around PSS/SSS/PBCH for 25-RB cells;
- the TBS table for DCI 1C (from memory, no second source).

Other limitations:

- only transport blocks with a single code block (≤ 6120 bits), which is enough for SI;
- no decoding of user PDSCH, PMCH/MBSFN or PHICH (ACK/NACK);
- SIB2 and later: the built-in report only names the SIB types; the full contents need
  the Wireshark export;
- TDD: the UL/DL configuration is only known from SIB1. Before that, only subframes 0
  and 5 are analyzed, and special subframes are skipped;
- not real time: about 4–6 ms per subframe with numba (see Performance), so `monitor`
  works in bursts with gaps;
- RSRP is reported in dBFS. A value in dBm needs calibration of the receive chain;
- NR: SS/PBCH block, MIB, SIB1 and SI messages on CORESET#0 (no paging, no user
  data); the built-in report names the SIBs of an SI message and shows only the head
  of SIB2; FR1 only, SS/PBCH-CORESET multiplexing pattern 1, bands with a 5/10 MHz minimum channel
  bandwidth (the CORESET#0 tables of n79/n104 are not included); the built-in SIB1
  report stops after frequencyInfoDL (the rest is in the Wireshark export).

**USRP B210 (a clone, USB 3)**, same location: LTE and NR decode with the defaults
(gain 53 dB, no `--ppm`). Compared with the HackRF without a working RF amplifier, the
n78 cell rose from about −4 to +8 dB SS-SINR and its SIB1 PDSCH from −3 to +11 dB,
and two scans of bands 1, 3, 7, 8, 20, 28 and 38 found 18 and 19 LTE cells, five of
them never seen with the HackRF, one in band 28 (a single scan with either receiver
misses a few weak co-channel cells; `cell` on their EARFCN finds them). A 20 MHz LTE cell
decodes from a native 30.72 Msps capture, an NR SSB search runs on 40 Msps captures,
and `monitor` lowered the gain on clipping.

With the PPS output of the clone's GPS module on the time input, `ltescan pps` measured
−0.896 ppm (1-s intervals quantized to one 62.5 ns tick at a 16 MHz master clock, s.d.
0.01–0.03 ppm) and gave the same value within 0.001 ppm at master clocks of 15.36, 30.72
and 40 MHz; the LTE cells had suggested −0.9 ppm. With `--ppm pps` a scan of bands 20
and 3 found a residual error of −0.03 ppm and band 3 cells within ±15 Hz CFO instead of
about −1.65 kHz, and a 60-burst `monitor` kept tracking across its switch to 30.72 Msps.

## Legal notes

The tool passively receives and decodes only **broadcast** information (MIB, SIBs, GSM
System Information,
random access responses) that is transmitted openly to all terminals. It does not
decode user traffic. Paging is decoded only on request (`--paging`, `gsm-monitor`), and the subscriber
identities in it (S-TMSI, TMSI, IMSI) are always zeroed before anything is reported or
exported. The discovered C-RNTIs and temporary C-RNTIs are short-lived radio
identifiers that are not linked to a subscriber's identity. Receiving
and analyzing radio signals is subject to local law (for example, rules on the secrecy
of communications). The tool is intended for educational, research and measurement use.

## Authors

- Przemysław Frasunek <przemyslaw@frasunek.com>
- Claude (Anthropic), via Claude Code

## License

MIT, see [LICENSE](LICENSE).

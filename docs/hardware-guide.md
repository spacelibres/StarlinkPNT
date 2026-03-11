# Hardware Guide — Starlink LEO-PNT

Przewodnik zakupowy: od pierwszych testów do produkcyjnego systemu TDOA.

**Zasada:** żaden element z wcześniejszego etapu nie jest wyrzucany — każdy ma rolę
w setupie produkcyjnym.

---

## Łańcuch sygnałowy

```
Starlink (Ku-band 10.7–12.75 GHz)
        │
        ▼
┌───────────────┐
│  Antena 60cm  │  Zysk ~33-36 dBi
│  offsetowa    │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│  LNB (Twin)   │  Konwersja Ku → IF (950–2150 MHz)
│  9.75/10.6 GHz│  LO = 9.75 GHz (low) / 10.6 GHz (high)
└───────┬───────┘
        │  kabel F-type 75Ω (5-10m)
        ▼
┌───────────────┐
│   Bias-T      │  Zasilanie LNB 13/18V DC
│   (13/18V)    │  przez kabel koncentryczny
└───────┬───────┘
        │  adapter F→SMA
        ▼
┌───────────────┐
│  SDR Receiver  │  RTL-SDR (2.4 MS/s) lub USRP B210 (56 MS/s)
│  (USB)         │  Tuning: IF 950–2150 MHz
└───────┬───────┘
        │  USB 3.0
        ▼
┌───────────────┐
│  PC + slpnt   │  Analiza: iq-capture → iq-spectrum → iq-detect
└───────────────┘
```

---

## Etap 1 — Pierwsze testy (PLN ~350-500)

Cel: złapać i zobaczyć rzeczywisty sygnał Starlink w IF.

| Element | Cena (PLN) | Model / uwagi | Rola w produkcji |
|---------|-----------|----------------|------------------|
| Antena offsetowa 60-80 cm | 30-60 | Używana z OLX (Corab, Triax) | Stacja 1 |
| LNB Twin Ku-band | 40-80 | Inverto Black Ultra Twin (IDLB-TWNL40) | Stacja 1 |
| RTL-SDR Blog V4 | 120-150 | Z TCXO 0.5 ppm, R828D tuner | Monitor / backup |
| Bias-T 12-18V | 50-80 | Nooelec Bias Tee / RTL-SDR Blog V3 | Stacja 1 |
| Kabel F-type 75Ω, 5-10m | 30-50 | RG-6 quad shield | Stacja 1 |
| Adaptery F↔SMA + barrel | 20-30 | Zestaw 5 szt | Stacja 1 |

**Co testujesz:**
```bash
# Pierwsze nagranie (antena na ~40° elewacji, w kierunku satelitów)
slpnt iq-capture --freq 1.55e9 --rate 2.4e6 --duration 10 --backend rtlsdr

# Analiza
slpnt iq-info last_capture.sigmf-meta
slpnt iq-spectrum last_capture.sigmf-meta
slpnt iq-detect last_capture.sigmf-meta

# Dashboard wizualizacja
slpnt dashboard
# → zakładka "Spectrum / IQ" → załaduj plik
```

**Oczekiwany wynik:** widoczne sygnały z dryftem Dopplerowskim 1-150 kHz/s
na waterfallu; `iq-detect` raportuje kandydatów Starlink z confidence > 0.5.

---

## Etap 2 — Upgrade SDR (PLN ~2000-5500)

Cel: pełna szerokość kanału Starlink (240 MHz), precyzyjny zegar.

| Element | Cena (PLN) | Model / uwagi | Rola w produkcji |
|---------|-----------|----------------|------------------|
| **Opcja A: USRP B210** | 4500-5000 | Ettus Research, 56 MS/s, 70 MHz–6 GHz | Stacja 1 główny |
| **Opcja B: HackRF One** | 800-1200 | 20 MS/s, 1 MHz–6 GHz | Alternatywa budżetowa |
| **Opcja C: Airspy R2** | 700-900 | 10 MS/s, lepszy dynamic range | Alternatywa budżetowa |
| GPSDO (ref 10 MHz) | 400-800 | Leo Bodnar mini GPSDO | Referencja zegarowa |
| Splitter RF 1→2 | 80-120 | Mini-Circuits ZX10-2-42-S+ | Dwa SDR, jeden sygnał |

**RTL-SDR z Etapu 1 zostaje jako:**
- Drugi kanał odbioru (wstęp do TDOA)
- Szybki monitor widma (quick-look)
- Backup receiver

**Nowe możliwości:**
- Pełna analiza OFDM (subcarrier spacing ~240 kHz)
- Koherentny odbiór z referencją GPSDO
- Carrier-phase measurement (carrier_phase.py)
- Precyzyjne Doppler extraction (doppler_extract.py)

---

## Etap 3 — Produkcyjny TDOA (PLN ~8000-15000)

Cel: dwie zsynchronizowane stacje, pozycjonowanie TDOA.

| Element | Cena (PLN) | Model / uwagi |
|---------|-----------|----------------|
| 2× USRP B210 | ~10000 | Dwa koherentne kanały |
| 2× antena sat 60-80 cm | ~100 | Baza >100m między stacjami |
| 2× LNB + kable + bias-T | ~300 | Identyczny setup na obu stacjach |
| GPSDO z dystrybucją 10 MHz | ~1500 | Leo Bodnar GPSDO + splitter |
| Ettus Octoclock (opcja) | 500-1000 | 8-portowa dystrybucja 10 MHz |
| Ethernet switch + kable | ~200 | Synchronizacja danych |

**Pipeline produkcyjny:**
```bash
# Stacja 1
slpnt iq-capture --freq 1.55e9 --rate 56e6 --backend usrp --duration 60

# Stacja 2 (synchronicznie)
slpnt iq-capture --freq 1.55e9 --rate 56e6 --backend usrp --duration 60

# TDOA processing
slpnt solve --iq station1.sigmf-meta station2.sigmf-meta --method tdoa
slpnt dashboard  # wizualizacja wyniku
```

---

## Parametry systemu (z kodu)

Wartości domyślne zdefiniowane w `starlink_pnt/core/__init__.py`:

| Parametr | Wartość | Opis |
|----------|---------|------|
| Ku-band min | 10.7 GHz | Dolna granica pasma Starlink |
| Ku-band max | 12.75 GHz | Górna granica pasma |
| Ku-band center | 11.7 GHz | Typowa częstotliwość środkowa |
| LNB LO (low) | 9.75 GHz | Oscylator lokalny — pasmo niskie |
| LNB LO (high) | 10.6 GHz | Oscylator lokalny — pasmo wysokie |
| IF center (post-LNB) | 1.55 GHz | Domyślna częst. strojenia SDR |
| IF range | 950–2150 MHz | Zakres wyjścia IF z LNB |
| RTL-SDR sample rate | 2.4 MS/s | Domyślna prędkość próbkowania |
| USRP B210 BW | 56 MS/s | Maks. szerokość pasma chwilowa |
| USRP B210 range | 70 MHz–6 GHz | Zakres strojenia |
| RF gain | 40 dB | Domyślne wzmocnienie |

---

## Obsługiwane formaty IQ

System obsługuje formaty ze wszystkich popularnych narzędzi SDR:

| Format | Rozszerzenie | Źródło |
|--------|-------------|--------|
| Complex float32 | `.raw`, `.cf32`, `.fc32`, `.complex` | GNU Radio |
| Complex float64 | `.cf64` | GNU Radio (double) |
| Unsigned int8 | `.cu8` | RTL-SDR domyślny |
| Signed int8 | `.cs8` | RTL-SDR alternatywny |
| Signed int16 | `.ci16`, `.s16`, `.sc16` | HackRF, Airspy |
| WAV (IQ stereo) | `.wav` | SDR#, HDSDR, SDR++ |
| SigMF | `.sigmf-meta` + `.sigmf-data` | Standard metadanych |
| NumPy | `.npy` | Python ecosystem |

---

## Gdzie szukać nagrań IQ do testów

Przed zakupem sprzętu możesz testować pipeline na publicznie dostępnych nagraniach:

1. **Zenodo** — akademickie datasety satelitarne IQ
2. **GitHub gr-starlink** — projekt GNU Radio do odbioru Starlink
3. **Reddit r/RTLSDR** — community nagrania z różnych zakresów
4. **SigIDWiki** — identyfikacja sygnałów z przykładowymi nagraniami
5. **IQEngine** (iqengine.org) — przeglądarka nagrań IQ online

---

## Diagram reużywalności sprzętu

```
Etap 1 (testy)           Etap 2 (upgrade)         Etap 3 (produkcja)
─────────────────        ─────────────────        ─────────────────
Antena 60cm ──────────── Antena ───────────────── Antena (stacja 1)
LNB Twin ─────────────── LNB ─────────────────── LNB (stacja 1)
RTL-SDR V4 ───────────── RTL-SDR (monitor) ───── RTL-SDR (quick-look)
Kable/adaptery ────────── Kable ──────────────── Kable (stacja 1)
Bias-T ────────────────── Bias-T ─────────────── Bias-T (stacja 1)
                          + USRP B210 ─────────── USRP B210 (stacja 1)
                          + GPSDO ─────────────── GPSDO (ref clock)
                          + Splitter ───────────── Splitter
                                                   + 2. antena + LNB
                                                   + 2. USRP B210
                                                   + Octoclock
```

**Koszt łączny od zera do produkcji:** PLN ~10,000-16,000
**Koszt samych testów (Etap 1):** PLN ~350-500

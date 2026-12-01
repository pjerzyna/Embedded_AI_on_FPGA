# Embedded AI (AGH) — Akceleracja predykcji LOB na SoC FPGA (**Kria KV260**)

Kompletny przepływ **hardware–software co-design** dla niskoopóźnieniowej predykcji mikroruchów cen (`-1 / 0 / +1`) z arkusza zleceń NASDAQ LOB na platformę **AMD/Xilinx Kria KV260 (`XCK26`)**.  
Stan projektu: **Kroki 1–3 ukończone** (Baseline FP32 $\rightarrow$ Structured Pruning + PTQ/QAT INT8 + porównanie narzędzi $\rightarrow$ akcelerator Vitis HLS zweryfikowany w 100% bit-exact), gotowe do syntezy Vivado i benchmarku na płytce w Sali 107.

* Opis potoku danych, cech `compact64`, normalizacji i kompresji: [PIPELINE.md](PIPELINE.md)
* Instrukcja syntezy Vitis HLS, Vivado i benchmarku PYNQ na Kria KV260: [hls/README.md](hls/README.md)

---

## 1. Zbiorcze porównanie modeli i narzędzi FPGA (`all5`, `compact64`, `H = 20`)

Protokół bez wycieku danych: train/val `2019-03-27` (chronologicznie 85%/15%, bufor `purge = 30`, `causal_rolling W = 5000`), test `2020-01-30` (**3 366 456 próbek**). Wszystkie wyniki `QAT INT8` pochodzą ze **100% całkowitoliczbowego symulatora `BitExactIntegerCNN` (`FRAC_BITS = 24`, Banker's rounding)**.

| Model | Narzędzie FPGA | Struktura / Parametry | Rozmiar wag / drzew | Koszt obliczeniowy | Val Macro-F1 | **Test Macro-F1** | Test Acc | Kria KV260 (`XCK26`) |
| :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`Residual1DCNN P0` (QAT INT8)** | `Vitis HLS` | `64/128/64` (`70 851`) | `69.2 KB` INT8 | `622.8k` MAC | **`0.5471`** | **`0.4525`** | `49.30%` | TAK (`LO-Arch`) |
| **`Residual1DCNN P50` (QAT INT8)** ★ | `Vitis HLS` | `32/64/32` (`21 091`) | **`20.6 KB` INT8** | **`186.5k` MAC** (`-70%`) | **`0.5469`** | **`0.4515`** | `49.40%` | **TAK (złoty punkt Pareto)** |
| **`Residual1DCNN P75` (QAT INT8)** | `Vitis HLS` | `16/32/16` (`6 963`) | **`6.8 KB` INT8** | **`62.0k` MAC** (`-90%`) | `0.5395` | **`0.4478`** | `48.66%` | **TAK (kompresja 40.7×)** |
| `CompactMLP (win640, FP32)` | `hls4ml` | `640→128→64→3` (`90 883`) | `88.8 KB` *(INT8)* | `90.3k` MAC | `0.5370` | `0.4384` | `51.58%` | TAK (`reuse factor`) |
| `CompactMLP (last64, FP32)` | `hls4ml` | `64→128→64→32→3` (`19 203`) | `18.8 KB` *(INT8)* | `18.5k` MAC | `0.5286` | `0.4237` | `51.31%` | TAK (niski koszt) |
| `XGBoost Full` (`d=5`, 192 cechy) | `Conifer` | `900 drzew` | `3.47 MB` JSON | `54 530` węzłów | `0.5369` | `0.4318` | `52.40%` | NIE (`>100%` LUT) |
| `XGBoost Conifer-M` (`d=4`, 192 cechy) | `Conifer` | `150 drzew` | `~440 KB` JSON | `4 650` węzłów | `0.5179` | `0.4062` | `53.17%` | TAK (LUT) |
| `XGBoost Conifer-S` (`d=4`, 64 cechy) | `Conifer` | `90 drzew` | `~260 KB` JSON | `2 788` węzłów | `0.4817` | `0.3600` | `52.50%` | TAK (ultra-lekki LUT) |
| `LOBDeepGatedNet` *(no-leak, in-day)* | `GPU / PyTorch` | `d=320`, 3 bloki (`2 274 259`) | `2.17 MB` *(INT8)* | `2 261k` MAC | `0.4219` | `0.4274` | `65.22%` | NIE (`>BRAM36`, SiLU/SE) |
| `LOBDeepGatedNet` *(oryginał z wyciekiem)*\* | `GPU / PyTorch` | `d=320`, 3 bloki (`2 273 747`) | `2.17 MB` *(INT8)* | `2 261k` MAC | — | `0.7169`\* | `74.03%`\* | NIE |

*\*Skąd różnica `0.7169 → 0.4274` (`-28.95` pkt Macro-F1)? W oryginalnym treningu użyto symetrycznej etykiety `smooth` ($m_{\text{fut}} - m_{\text{past}} = (m_{\text{fut}} - m_t) + (m_t - m_{\text{past}})$) przy jednoczesnym podaniu na wejściu cechy `dev_ma_20` $= (m_t - m_{\text{past}})/\text{spread}_t$ — klasyczny **target leakage** (Briola et al. 2025). Po zmianie celu na czysto przyszłościowy $m_{\text{fut}} - m_t$ (Eq. 3 `LOB-FPGA`) wynik spadł do realnego `0.4274`.*

---

## 2. Kluczowe wnioski z kompresji (Krok 2)

* **Structured Channel Pruning (`src/pruning.py`):** sprzężone przycinanie kanałów (szerokości podzielne przez 8/16 pod Vitis HLS) + recovery fine-tuning usuwa **70% wag/MAC** (`P50`: `-0.14` pkt F1) oraz **90% wag/MAC** (`P75`: `-0.47` pkt F1). Próg załamania pojawia się dopiero przy `P87` (`-96.3%` wag, `-1.69` pkt).
* **Analiza szerokości bitowej PTQ vs QAT (`src/quantization.py`):**
  * **`INT8`** jest punktem Pareto-optymalnym (`QAT INT8 = 0.4525` vs `FP32 = 0.4527`, strata `-0.02` pkt; `2× MAC` na blok `DSP48E2`).
  * Poniżej 8 bitów spadek przyspiesza (`INT6 QAT = 0.4472`), a przy **`INT4`** `PTQ` załamuje się do poziomu losowego (`0.3360`, `-11.67` pkt), gdzie `QAT` ratuje `+5.92` pkt (`0.3952`).
  * **Ablacja zaokrąglania (`P0 QAT INT8`):** zastąpienie **Banker's rounding** zwykłym obcinaniem (`>> 24`) zmienia **`8.11%`** predykcji i obniża Test Macro-F1 o `-0.36` pkt (`0.4525 → 0.4489`).
* **Łączna kompresja `Structured Pruning × QAT INT8` (nasz wkład ponad artykuł bazowy):**
  * **`P50 + QAT INT8`:** **13.4× mniejsze wagi** (`276.8 KB → 20.6 KB`, ~3.2% BRAM36 na KV260), `-70%` MAC, strata **`-0.12` pkt** (`0.4515`).
  * **`P75 + QAT INT8`:** **40.7× mniejsze wagi** (`276.8 KB → 6.8 KB`, ~1.0% BRAM36 na KV260), `-90%` MAC, strata **`-0.49` pkt** (`0.4478`).

---

## 3. Akcelerator Vitis HLS, weryfikacja bit-exact i latencja `batch = 1` (Krok 3)

Rdzeń C++ ([`hls/src/lob_inference.cpp`](hls/src/lob_inference.cpp)) z wyeksportowanymi nagłówkami `hls/weights/weights_{P0,P50,P75}_int8.h` przeszedł lokalną weryfikację `g++ -O3 -Wall -Wextra` dla **wszystkich 6 kombinacji (`P0 / P50 / P75` × `ARCH_LO / ARCH_MIXED`)**:
* **Zgodność bitowa C++ $\leftrightarrow$ Python `BitExactIntegerCNN`:** **`1000 / 1000` okien (`100.00%`), `max |diff| = 0 LSB`** na rzeczywistych próbkach NASDAQ `2020-01-30`.

Porównanie zmierzonej latencji `batch = 1` (3 000 iteracji) na CPU/GPU z szacunkiem deterministycznego rdzenia FPGA na **Kria KV260 (`XCK26`: 117 120 LUT, 1 248 DSP48E2, 144 BRAM36)**:

| Model | PyTorch CPU (`med / p99`) | ONNXRuntime CPU (`med / p99`) | RTX 3050 GPU (`med / p99`) | **Kria KV260 `LO-Arch` (szac. 100 / 200 MHz, $\sigma = 0$)** | Szac. `DSP48E2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`P0`** (`622.8k` MAC) | `523.6 / 912.5 µs` | `111.4 / 129.9 µs` | `203.9 / 378.9 µs` (`1.86×`) | `~37 µs` / `~19 µs` | `~480–960` |
| **`P50`** (`186.5k` MAC) ★ | `194.8 / 384.5 µs` | `32.6 / 35.8 µs` | **`206.2 / 631.0 µs` (`3.06×`)** | **`~19.5 µs` / `~9.8 µs`** | **`~288–576`** |
| **`P75`** (`62.0k` MAC) | `149.2 / 251.1 µs` | `21.8 / 34.0 µs` | **`192.0 / 343.4 µs` (`1.79×`)** | **`~10.5 µs` / `~5.3 µs`** | **`~170–340`** |

**Wniosek sprzętowy:** przy `batch = 1` na GPU wycięcie 70–90% operacji MAC nie przyspiesza inferencji (`~200 µs` stałego narzutu kernela + ogony `p99` do `631 µs`), podczas gdy na **Kria KV260 FPGA** pruning przekłada się bezpośrednio na deterministyczną latencję **~10–20 µs ($\sigma = 0$)** i kilkukrotnie niższe zużycie `DSP48E2`/`LUT`.

---

## 4. Struktura repozytorium

```text
src/         # features.py (compact64/full96/raw40), data.py (purge + causal_rolling),
             # export_utils.py (PyTorch/QKeras/XGBoost), models/{cnn1d,mlp}.py,
             # pruning.py, quantization.py (PTQ/QAT/BitExact/weights.h), train*.py
scripts/     # prepare_dataset.py, run_benchmark_3way.py, run_pruning_sweep.py,
             # run_quantization_study.py, run_stage23_baselines.py, benchmark_host_latency.py
hls/         # Vitis HLS C++ (src/, weights/, tb/, scripts/run_hls.tcl, pynq_kv260_bench.py)
checkpoints/ # Wytrenowane modele (FP32, pruned, quantized INT8, ONNX pod ARM PS, XGBoost JSON)
```

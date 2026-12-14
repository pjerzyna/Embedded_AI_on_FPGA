# Embedded AI (AGH) — Akceleracja predykcji LOB na SoC FPGA (**Kria KV260**)

Kompletny przepływ **hardware–software co-design** dla mikrosekundowej predykcji mikroruchów cen (`-1 / 0 / +1`) z arkusza zleceń NASDAQ LOB na platformę **AMD/Xilinx Kria KV260 (`XCK26`)**.  
Stan projektu: **wszystkie etapy (Kroki 1–4) ukończone i zweryfikowane na fizycznej płytce Kria KV260** — **`1000 / 1000` (`100.00%`, `0 LSB`)** zgodności bitowej w krzemie, **`24.70 µs`** obliczeń FPGA PL (`22.73×` szybciej niż ARM Cortex-A53 PS, `8.35×` szybciej w medianie i `25.48×` w `p99` niż RTX 3050).

* Opis potoku danych, cech `compact64`, normalizacji, kompresji i wdrożenia: [PIPELINE.md](PIPELINE.md)
* Instrukcja syntezy Vitis HLS 2025.1, Vivado (skrypt 1-komendowy) i benchmarku na Kria KV260: [hls/README.md](hls/README.md)
* Komplet oficjalnych liczb do raportu (CSV): [overleaf/kv260_P50_post_route_metrics.csv](overleaf/kv260_P50_post_route_metrics.csv)

---

## 1. Zbiorcze porównanie modeli i narzędzi FPGA (`all5`, `compact64`, `H = 20`)

Protokół bez wycieku danych: train/val `2019-03-27` (chronologicznie 85%/15%, bufor `purge = 30`, `causal_rolling W = 5000`), test `2020-01-30` (**3 366 456 próbek**). Wszystkie wyniki `QAT INT8` pochodzą ze **100% całkowitoliczbowego symulatora `BitExactIntegerCNN` (`FRAC_BITS = 24`, Banker's rounding)**.

| Model | Narzędzie FPGA | Struktura / Parametry | Rozmiar wag / drzew | Koszt obliczeniowy | Val Macro-F1 | **Test Macro-F1** | Test Acc | Kria KV260 (`XCK26`) |
| :--- | :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`Residual1DCNN P0` (QAT INT8)** | `Vitis HLS` | `64/128/64` (`70 851`) | `69.2 KB` INT8 | `622.8k` MAC | **`0.5471`** | **`0.4525`** | `49.30%` | TAK (`LO-Arch`) |
| **`Residual1DCNN P50` (QAT INT8)** ★ | `Vitis HLS` | `32/64/32` (`21 091`) | **`20.6 KB` INT8** | **`186.5k` MAC** (`-70%`) | **`0.5469`** | **`0.4515`** | `49.40%` | **WDR. NA KRII (`22.6%` LUT)** |
| **`Residual1DCNN P75` (QAT INT8)** | `Vitis HLS` | `16/32/16` (`6 963`) | **`6.8 KB` INT8** | **`62.0k` MAC** (`-90%`) | `0.5395` | **`0.4478`** | `48.66%` | TAK (kompresja `40.7×`) |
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
  * **`P50 + QAT INT8`:** **13.4× mniejsze wagi** (`276.8 KB → 20.6 KB`), `-70%` MAC, strata **`-0.12` pkt** (`0.4515`).
  * **`P75 + QAT INT8`:** **40.7× mniejsze wagi** (`276.8 KB → 6.8 KB`), `-90%` MAC, strata **`-0.49` pkt** (`0.4478`).

---

## 3. Wdrożenie i pomiary na fizycznej **Kria KV260** (Kroki 3–4)

### 3.1. Zasoby, timing i moc Post-Route (Vivado 2025.1, `xck26-sfvc784-2LV-c`, `P50 + ARCH_LO @ 100 MHz`)

| Metryka (`design_1_wrapper`, Post-Route) | Wynik | Dostępne (KV260) | Utylizacja / Uwagi |
| :--- | :---: | :---: | :--- |
| **CLB LUTs** | **26 504** | 117 120 | **22.63%** (`26 350` logic + `154` SRL) |
| **CLB Registers (FF)** | **20 233** | 234 240 | **8.64%** (`0` zatrzasków) |
| **DSP48E2** | **548** | 1 248 | **43.91%** |
| **Block RAM (`RAMB36`) / `URAM`** | **1 / 0** | 144 / 64 | **0.69% / 0.00%** (wagi w rejestrach/LUT-ROM) |
| **Timing (`clk_pl_0 = 100 MHz`)** | **`WNS = +1.012 ns`** | `106 407` ścieżek | **0 naruszeń**, `WHS = +0.014 ns` ($F_{\max} \approx 111.3\text{ MHz}$) |
| **Moc dynamiczna `lob_inference_0`** | **`0.467 W`** | — | Cały PL (+ statyka `0.303 W`): `0.774 W`; cały SoC (+ PS8): `3.190 W` (`32.4 °C`) |
| **Energia / inferencję (PL)** | **`11.39 µJ`** *(IP)* | — | **`18.87 µJ`** *(cały PL dynamic + static)* |
| **Latencja sprzętowa rdzenia (PL)** | **`24.38 µs`** | — | Dokładnie **`2 438` cykli** @ 100 MHz ($\sigma = 0$) |

### 3.2. Pomiary na fizycznej płytce Kria KV260 vs GPU/CPU (`P50`, `batch = 1`, 1 000 okien NASDAQ `2020-01-30`)

| Platforma | Mediana | p99 | `p99 / Med` | Zgodność bitowa | Speedup vs ARM PS | Speedup vs RTX 3050 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kria KV260 FPGA PL** *(C++ `/dev/mem` compute)* | **`24.70 µs`** | **`24.76 µs`** | **`1.002×`** | **`1000/1000` (`0 LSB`)** | **`22.73×`** | **`8.35×`** *(p99: **`25.48×`**)* |
| **Kria KV260 PS+PL** *(C++ `/dev/mem` pełne MMIO)* | **`41.20 µs`** | **`41.45 µs`** | **`1.006×`** | **`1000/1000` (`0 LSB`)** | **`13.63×`** | **`5.00×`** *(p99: **`15.22×`**)* |
| **Kria KV260 PS+PL** *(Python PYNQ end-to-end)* | `85.49 µs` | `110.18 µs` | `1.29×` | **`1000/1000` (`0 LSB`)** | `6.57×` | `2.41×` *(p99: `5.73×`)* |
| **Kria KV260 ARM Cortex-A53 PS** *(C++ `g++ -O3` INT8)* | `561.55 µs` | `579.71 µs` | `1.03×` | `1000/1000` (`0 LSB`) | `1.00×` | `0.37×` |
| **NVIDIA RTX 3050 GPU** *(host, PyTorch FP32)* | `206.18 µs` | `630.96 µs` | `3.06×` | FP32 ref | `2.72×` | `1.00×` |
| **Host CPU x86** *(PyTorch / ONNXRuntime FP32)* | `194.8 / 32.6 µs` | `384.5 / 35.8 µs` | `1.97× / 1.10×` | FP32 ref | — | — |

### 3.3. Wykryty i naprawiony błąd kompilatora AMD Vitis HLS 2025.1 (`DSP48E2 18ns`)

Podczas pierwszej weryfikacji Hardware-in-the-Loop (HIL) na fizycznej Krii układ zwrócił jedynie `22/1000` dokładnych logitów (`858/1000` klas), mimo że C-Sim dawał `1000/1000 (0 LSB)`. C/RTL Co-Simulation (`xsim`) odtworzyło wynik Krii 1:1. Analiza wygenerowanego Verilogu ujawniła błąd generatora `lob_inference_am_addmul_22s_22s_18ns_41_4_1.v`: Vitis HLS 2025.1 zmapował **18-bitowy bez znaku** mnożnik rekwantyzacji **`CONV1_M[23] = 137 372`** ($\ge 2^{17}$) na 18-bitowy port *ze znakiem* bloku `DSP48E2` (`wire signed [17:0] b = $unsigned(in2)`), zamieniając go na **`-124 772`** *(podmiana tego jednego kanału w C++ odtworzyła dokładnie `22/1000` i `858/1000`)*. Jawne przypisanie skalarnej mnożarki rekwantyzacji (6 instancji w całym chipie) do logiki LUT w [`hls/src/lob_arith.h`](hls/src/lob_arith.h) (`#pragma HLS BIND_OP variable=prod op=mul impl=fabric`) wyeliminowało wadliwy blok DSP i przywróciło **`1000 / 1000 (100.00%, 0 LSB)`** zarówno w C/RTL Co-Sim, jak i na fizycznej Krii KV260.

---

## 4. Struktura repozytorium

```text
src/         # features.py (compact64/full96/raw40), data.py (purge + causal_rolling),
             # export_utils.py (PyTorch/QKeras/XGBoost), models/{cnn1d,mlp}.py,
             # pruning.py, quantization.py (PTQ/QAT/BitExact/weights.h), train*.py
scripts/     # prepare_dataset.py, run_benchmark_3way.py, run_pruning_sweep.py,
             # run_quantization_study.py, run_stage23_baselines.py, benchmark_host_latency.py
hls/         # Vitis HLS C++ (src/, weights/, tb/{tb_lob_inference,bench_kv260_cpp}.cpp,
             # scripts/{run_hls.tcl, build_vivado_kv260.tcl, pynq_kv260_bench.py})
checkpoints/ # Wytrenowane modele (FP32, pruned, quantized INT8, ONNX, XGBoost JSON)
overleaf/    # Zbiorcze pliki CSV z oficjalnymi wynikami Post-Route i pomiarami z Krii KV260
```

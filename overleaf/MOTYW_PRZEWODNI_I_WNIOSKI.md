# Motyw przewodni i kluczowe wnioski projektu (*Embedded AI na SoC FPGA — Kria KV260*)

> **Teza przewodnia:**  
> W zastosowaniach sztucznej inteligencji czasu rzeczywistego z pojedynczym próbkowaniem (`batch = 1`, mikrosekundowe okno decyzyjne dla arkusza zleceń LOB) nie wygrywa największa sieć uruchamiana na GPU, lecz ścisły **hardware–software co-design**: jednoczesne dopasowanie inżynierii cech, strukturalnej kompresji i arytmetyki stałoprzecinkowej do architektury FPGA. Takie podejście zapewnia **deterministyczną latencję (`p99 / mediana = 1.002×`)**, **25× niższe ogony opóźnień niż na GPU** oraz **dwa rzędy wielkości niższe zużycie energii** — przy zachowaniu pełnej jakości predykcji i 100% zgodności bitowej w krzemie.

---

## 1. Zestawienie czasowo-szybkościowe (`Residual1DCNN-P50`, `batch = 1`)

![Porównanie latencji i przyspieszenia Kria KV260 FPGA vs GPU i CPU](latency_comparison_kv260.png)

*(Wersja wektorowa pod Overleaf/LaTeX: `overleaf/latency_comparison_kv260.pdf`; surowe liczby: `overleaf/kv260_P50_post_route_metrics.csv`; skrypt generujący: `scripts/plot_overleaf_latency.py`).*

| Platforma (`P50`, `21 091` param., `186.5k` MAC, `1 000` okien NASDAQ `2020-01-30`) | Mediana | `p99` | `p99 / Med` | Zgodność bitowa | Speedup vs ARM PS | Speedup vs RTX 3050 (`med / p99`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kria KV260 FPGA PL** *(Post-Route 100 MHz, 2 438 cykli)* | **24.38 µs** | **24.38 µs** | `1.000×` | `1000/1000` (`0 LSB`) | `23.03×` | `8.46× / 25.88×` |
| **Kria KV260 FPGA PL** *(fizyczna płytka, C++ `/dev/mem`)* | **24.70 µs** | **24.76 µs** | **`1.002×`** | **`1000/1000` (`0 LSB`)** | **`22.73×`** | **`8.35× / 25.48×`** |
| **Kria KV260 FPGA PS+PL** *(fizyczna płytka, C++ pełne MMIO)* | **41.20 µs** | **41.45 µs** | **`1.006×`** | **`1000/1000` (`0 LSB`)** | **`13.63×`** | **`5.00× / 15.22×`** |
| **Kria KV260 FPGA PS+PL** *(fizyczna płytka, Python PYNQ)* | `85.49 µs` | `110.18 µs` | `1.29×` | **`1000/1000` (`0 LSB`)** | `6.57×` | `2.41× / 5.73×` |
| **Kria KV260 ARM Cortex-A53 PS** *(C++ `g++ -O3` INT8)* | `561.55 µs` | `579.71 µs` | `1.03×` | `1000/1000` (`0 LSB`) | `1.00×` | `0.37× / 1.09×` |
| **Host CPU x86** *(ONNXRuntime FP32)* | `32.56 µs` | `35.77 µs` | `1.10×` | FP32 ref | `17.25×` | `6.33× / 17.64×` |
| **Host CPU x86** *(PyTorch FP32)* | `194.78 µs` | `384.48 µs` | `1.97×` | FP32 ref | `2.88×` | `1.06× / 1.64×` |
| **NVIDIA RTX 3050 GPU** *(PyTorch FP32)* | `206.18 µs` | `630.96 µs` | **`3.06×`** | FP32 ref | `2.72×` | `1.00× / 1.00×` |

---

## 2. Pięć filarów projektu (co realnie udowodniliśmy)

### Filar 1: Dlaczego FPGA wygrywa z GPU i ARM w AI czasu rzeczywistego (`batch = 1`)
* **Pułapka GPU przy `batch = 1`:** Na RTX 3050 redukcja złożoności modelu o 70–90% (`P0 → P50 → P75`) nie obniżyła latencji (`~192–206 µs` stałego narzutu wywołania kernela i transferu PCIe), a 99. percentyl sięga **`630.96 µs`** (`3.06×` mediany).
* **Determinizm i efektywność energetyczna FPGA:** W pełni on-chipowy potok `lob_inference_0` (zero odwołań do DDR4) na Krii KV260 osiąga **`24.70 µs`** obliczeń (`p99 = 24.76 µs`, rozrzut **`1.002×`**) oraz **`41.20 µs`** end-to-end z transferem 640 B przez AXI4-Lite — przy mocy dynamicznej samego IP **`0.467 W`** (**`11.39 µJ`/inferencję**, cały SoC z ARM PS8: `3.190 W`, temp. `32.4 °C`).

### Filar 2: Wkład badawczy ponad artykuł bazowy (S. Liu 2026) — `Structured Pruning × QAT INT8`
* Artykuł bazowy ograniczył się do kwantyzacji `INT8` na pełnej architekturze (`P0`).
* Sprzężony *Structured Channel Pruning* (zachowujący szerokości kanałów podzielne przez 8/16 pod Vitis HLS) połączony z **QAT INT8** zmniejszył model **`P50`** o **13.4× pod względem pamięci wag** (`276.8 KB → 20.6 KB`) i **-70% MAC** przy stracie zaledwie **`-0.12` pkt Macro-F1** (`0.4527 → 0.4515`), a wariant **`P75`** o **40.7×** (`6.8 KB`, `-90%` MAC, strata `-0.49` pkt).
* Dzięki temu cały rozpakowany akcelerator `P50 + ARCH_LO` zajmuje na układzie `xck26` zaledwie **22.63% LUT (`26 504`)**, **8.64% FF (`20 233`)**, **43.91% DSP48E2 (`548`)** i **0.69% BRAM (`1 × RAMB36`)**, zamykając timing 100 MHz z **`WNS = +1.012 ns`** (`0 / 106 407` naruszeń).
* Badanie szerokości bitowej (`FP32 / INT16 / INT8 / INT6 / INT4`) wykazało próg załamania przy **`INT4`** (`PTQ -11.67` pkt, `QAT -5.75` pkt), co jednoznacznie wskazuje **`INT8` na DSP48E2** (Vitis HLS) jako punkt Pareto-optymalny zamiast 1–4-bitowego `FINN`.

### Filar 3: Porównanie 3 narzędzi i rodzin modeli pod FPGA
Na tym samym bezwyciekowym podziale danych zestawiliśmy:
* `Vitis HLS` (**`Residual1DCNN P50 QAT INT8`**): **`0.4515`** Test Macro-F1 (`20.6 KB` wag) — **najwyższa jakość i najniższa latencja**,
* `hls4ml` (`CompactMLP win640` / `last64`): `0.4384` / `0.4237`,
* `Conifer` (`XGBoost Conifer-M` 150 drzew / `Conifer-S` 90 drzew): `0.4062` / `0.3600` (pełny `XGBoost` 900 drzew ma `54.5k` węzłów i nie mieści się w LUT).

### Filar 4: Rygor metodyczny i inżynieria danych przed dokładaniem parametrów
* Zidentyfikowaliśmy i udowodniliśmy **target leakage** w symetrycznych etykietach DeepLOB (`m_fut - m_past` + cecha `dev_ma_20`): poprawka jednej linii celu na ściśle przyszłościowy `m_fut - m_t` (Eq. 3 `LOB-FPGA`) obniżyła pozorny wynik modelu `LOBDeepGatedNet` z `0.7169` do realnych **`0.4274`** (`-28.95` pkt).
* Ściśle przyczynowa normalizacja krocząca (`causal_rolling`, `W = 5000`) wyeliminowała *covariate shift* między sesjami `2019-03-27` a `2020-01-30` (`+9.32` pkt F1: `0.3595 → 0.4527`), a sprzętowy wektor cech **`compact64`** (wyrównany do potęg 2) zastąpił ciężki `full96` bez straty jakości.

### Filar 5: Krytyczna rola weryfikacji *bit-exact* aż do fizycznego krzemu (HIL)
* Ablacja arytmetyki stałoprzecinkowej wykazała, że zastąpienie **Banker's rounding** prostym przesunięciem bitowym (`>> 24`) zmienia **`8.11%`** predykcji na zbiorze testowym (`-0.36` pkt Macro-F1).
* Weryfikacja **Hardware-in-the-Loop (HIL)** na fizycznej Krii KV260 wykryła rzeczywisty błąd generatora RTL w **AMD Vitis HLS 2025.1** (`lob_inference_am_addmul_22s_22s_18ns_41_4_1.v`): 18-bitowy mnożnik bez znaku `CONV1_M[23] = 137 372` ($\ge 2^{17}$) był mapowany na 18-bitowy port *ze znakiem* bloku `DSP48E2`, co mimo pozytywnego C-Sim (`1000/1000`) zamieniało go w `-124 772` i psuło `97.8%` logitów (`22/1000` exact, `858/1000` klas). Diagnoza w C/RTL Co-Sim (`xsim`) i obejście `#pragma HLS BIND_OP variable=prod op=mul impl=fabric` w `hls/src/lob_arith.h` przywróciły pełne **`1000 / 1000 (100.00%, max |diff| = 0 LSB)`** w krzemie.

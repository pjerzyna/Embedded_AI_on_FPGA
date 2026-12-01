# Vitis HLS Accelerator — `Residual1DCNN` INT8 pod **Kria KV260 (`XCK26`)**

Kompletny, sparametryzowany akcelerator C++ (Vitis HLS) realizujący w 100% całkowitoliczbowy potok wnioskowania z artykułu S. Liu (IEEE Access 2026), rozszerzony o nasze modele po **Structured Channel Pruning + QAT INT8** (`P0`, `P50`, `P75`).

---

## 1. Struktura katalogu `hls/`

```text
hls/
├── src/
│   ├── lob_config.h          # Wybór modelu (-DMODEL_P0/P50/P75) i architektury (-DARCH_LO/-DARCH_MIXED)
│   ├── lob_arith.h           # Rdzeń stałoprzecinkowy: Banker's rounding (>> 24), REQ_ADD (Eq. 11), GAP div10 (Alg. 1)
│   ├── lob_inference.h       # Nagłówek top-level IP: lob_inference(uint8_t[640], int8_t[3])
│   └── lob_inference.cpp     # 6-stopniowy potok HLS + pragmy AXI4-Lite CTRL, LO-Arch i Mixed-Folding
├── weights/
│   ├── weights_P0_int8.h     # 64/128/64 (69.2 KB INT8, 622.8k MAC, Test F1 = 0.4525)
│   ├── weights_P50_int8.h    # 32/64/32  (20.6 KB INT8, 186.5k MAC, Test F1 = 0.4515)  <- złoty punkt Pareto
│   └── weights_P75_int8.h    # 16/32/16  ( 6.8 KB INT8,  62.0k MAC, Test F1 = 0.4478)  <- ultra-szybki
├── tb/
│   ├── generate_vectors.py   # Generator 1000 rzeczywistych wektorów testowych NASDAQ (2020-01-30)
│   ├── tb_lob_inference.cpp  # Testbench C++ (CSIM / COSIM / g++): weryfikacja 100% bit-exactness
│   └── vectors_*_{in,ref,y}.bin
└── scripts/
    ├── run_hls.tcl           # Skrypt syntezy Vitis HLS pod xck26-sfvc784-2LV-c (Kria KV260)
    └── pynq_kv260_bench.py   # Benchmark na płytce Kria KV260: ARM Cortex-A53 (PS) vs FPGA (PL)
```

---

## 2. Analityczny budżet zasobów i latencji na **Kria KV260 (`xck26-sfvc784-2LV-c`)**

Zasoby układu `XCK26`: **117 120 LUT**, **1 248 DSP48E2**, **144 BRAM36 (648 KB)** + **64 URAM**.

| Wariant (`MODEL` / `ARCH`) | Wagi INT8 | `% BRAM36` | Szac. DSP48E2 *(z/bez 2× pack)* | Szac. cyklów rdzenia | Szac. latencja @ 100 MHz | Szac. latencja @ 200 MHz |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P0` / `ARCH_LO`** (`64/128/64`) | `69.2 KB` | ~11% | `~480–960` (38–77%) | `~3 700` | `~37 µs` | `~19 µs` |
| **`P50` / `ARCH_LO`** (`32/64/32`) ★ | **`20.6 KB`** | **~3.2%** | **`~288–576` (23–46%)** | **`~1 950`** | **`~19.5 µs`** | **`~9.8 µs`** |
| **`P75` / `ARCH_LO`** (`16/32/16`) | **`6.8 KB`** | **~1.0%** | **`~170–340` (14–27%)** | **`~1 050`** | **`~10.5 µs`** | **`~5.3 µs`** |
| **`P50` / `ARCH_MIXED`** (`fold 8/8/16`) | `20.6 KB` | ~3.2% | `~80–140` (6–11%) | `~8 500` | `~85 µs` | `~43 µs` |

*(Dokładne wartości po syntezie i Place & Route należy spisać z raportów `csynth_design` i Vivado w Sali 107).*

### Zweryfikowane wyniki przed syntezą (lokalnie)
* **Weryfikacja bit-exact C++ (`g++ -O3 -Wall -Wextra`, 1 000 rzeczywistych okien NASDAQ `2020-01-30`):** wszystkie 6 kombinacji (`P0 / P50 / P75` × `ARCH_LO / ARCH_MIXED`) osiągnęły **`1000 / 1000` (100.00%) zgodności logitów (`max |diff| = 0 LSB`)** względem `BitExactIntegerCNN` w Pythonie.
* **Referencyjna latencja hosta `batch = 1` (3 000 iteracji, `results/hls_bench/host_latency_batch1.json`):**
  * `P0`: PyTorch CPU `523.6 / 912.5 µs` | ONNXRuntime CPU `111.4 / 129.9 µs` | RTX 3050 GPU `203.9 / 378.9 µs`
  * `P50`: PyTorch CPU `194.8 / 384.5 µs` | ONNXRuntime CPU `32.6 / 35.8 µs` | RTX 3050 GPU `206.2 / 631.0 µs` (`p99/med = 3.06×`)
  * `P75`: PyTorch CPU `149.2 / 251.1 µs` | ONNXRuntime CPU `21.8 / 34.0 µs` | RTX 3050 GPU `192.0 / 343.4 µs`
* **Wyeksportowane modele ONNX pod benchmark ARM Cortex-A53 PS na Kria KV260:** `checkpoints/onnx/cnn1d_{P0,P50,P75}_fused.onnx`.

---

## 3. Instrukcja uruchomienia w Sali 107 (Vitis HLS + Vivado + Kria KV260)

### Krok A: Lokalna weryfikacja bit-exact C++ (bez Vitis HLS)
```bash
g++ -O3 -std=c++17 -Wno-unknown-pragmas -DMODEL_P50 -DARCH_LO \
    hls/src/lob_inference.cpp hls/tb/tb_lob_inference.cpp -o /tmp/tb_P50_LO
/tmp/tb_P50_LO hls/tb
```

### Krok B: Synteza Vitis HLS i eksport IP pod Kria KV260
```bash
# Domyślny złoty punkt Pareto: P50, LO-Arch, 100 MHz (xck26-sfvc784-2LV-c)
vitis_hls -f hls/scripts/run_hls.tcl

# Wariant ultra-szybki P75 @ 200 MHz (5 ns) + C/RTL Co-Simulation:
MODEL=P75 ARCH=ARCH_LO CLK_NS=5.0 RUN_COSIM=1 vitis_hls -f hls/scripts/run_hls.tcl

# Wariant energooszczędny / wielostrumieniowy (Mixed-Folding):
MODEL=P50 ARCH=ARCH_MIXED CLK_NS=10.0 vitis_hls -f hls/scripts/run_hls.tcl

# Pełny model bazowy P0 (do bezpośredniego porównania z artykułem S. Liu):
MODEL=P0 ARCH=ARCH_LO CLK_NS=10.0 vitis_hls -f hls/scripts/run_hls.tcl
```
Po syntezie paczka IP znajduje się w `<projekt>/sol_kv260/impl/ip/` (gotowa do dodania w **Vivado → IP Repository**).

### Krok C: Vivado Block Design + PYNQ na Kria KV260
1. W Vivado utwórz projekt dla płytki **Kria KV260 Vision AI Starter Kit**, dodaj Zynq UltraScale+ MPSoC (preset KV260) i wyeksportowane IP `lob_inference_0`.
2. Uruchom *Run Connection Automation* (połączy `s_axi_CTRL` z `M_AXI_HPM0_FPD` procesora ARM Cortex-A53), wygeneruj bitstream (`.bit`) oraz plik sprzętowy (`.hwh`).
3. Skopiuj na Kria KV260: `.bit`, `.hwh`, `hls/scripts/pynq_kv260_bench.py`, `hls/tb/vectors_P50_in.bin`, `hls/tb/vectors_P50_ref.bin` (oraz opcjonalnie eksport ONNX do benchmarku ARM PS) i uruchom:
```bash
sudo python3 pynq_kv260_bench.py \
    --bitstream lob_kv260_P50.bit \
    --vec-in vectors_P50_in.bin \
    --vec-ref vectors_P50_ref.bin
```

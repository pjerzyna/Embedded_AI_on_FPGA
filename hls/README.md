# Vitis HLS & Vivado Accelerator — `Residual1DCNN` INT8 na **Kria KV260 (`XCK26`)**

Kompletny, sparametryzowany akcelerator C++ (Vitis HLS 2025.1 + Vivado 2025.1) realizujący w 100% całkowitoliczbowy potok wnioskowania z artykułu S. Liu (IEEE Access 2026), rozszerzony o nasze modele po **Structured Channel Pruning + QAT INT8** (`P0`, `P50`, `P75`) i **zweryfikowany 1000/1000 bit-exact na fizycznej płytce Kria KV260**.

---

## 1. Struktura katalogu `hls/`

```text
hls/
├── src/
│   ├── lob_config.h           # Wybór modelu (-DMODEL_P0/P50/P75) i architektury (-DARCH_LO/-DARCH_MIXED)
│   ├── lob_arith.h            # Rdzeń stałoprzecinkowy: Banker's rounding (>> 24), REQ_ADD (Eq. 11),
│   │                          # GAP div10 (Alg. 1) + obejście błędu Vitis HLS 2025.1 DSP48E2 18ns (BIND_OP fabric)
│   ├── lob_inference.h        # Nagłówek top-level IP: lob_inference(uint8_t[640], int8_t[3])
│   └── lob_inference.cpp      # 6-stopniowy potok HLS + pragmy AXI4-Lite CTRL, LO-Arch i Mixed-Folding
├── weights/
│   ├── weights_P0_int8.h      # 64/128/64 (69.2 KB INT8, 622.8k MAC, Test F1 = 0.4525)
│   ├── weights_P50_int8.h     # 32/64/32  (20.6 KB INT8, 186.5k MAC, Test F1 = 0.4515) <- wdrożony na KV260
│   └── weights_P75_int8.h     # 16/32/16  ( 6.8 KB INT8,  62.0k MAC, Test F1 = 0.4478) <- ultra-lekki
├── tb/
│   ├── generate_vectors.py    # Generator 1000 rzeczywistych wektorów testowych NASDAQ (2020-01-30)
│   ├── tb_lob_inference.cpp   # Testbench C++ (CSIM / COSIM / g++): weryfikacja 100% bit-exactness
│   ├── bench_kv260_cpp.cpp    # Natywny benchmark C++ na Kria KV260: ARM Cortex-A53 PS vs FPGA PL (/dev/mem)
│   └── vectors_*_{in,ref,y}.bin
└── scripts/
    ├── run_hls.tcl            # Synteza Vitis HLS 2025.1 pod xck26-sfvc784-2LV-c (Kria KV260)
    ├── build_vivado_kv260.tcl # Pełny, czysty build Vivado 2025.1 od zera (.bit + .hwh -> deploy_kv260/)
    └── pynq_kv260_bench.py    # Benchmark Python PYNQ 3.x na Kria KV260 (1000 okien + bezpośredni mmap)
```

---

## 2. Oficjalne wyniki Post-Route i pomiary na fizycznej **Kria KV260 (`P50` + `ARCH_LO`, 100 MHz)**

Zasoby układu `xck26-sfvc784-2LV-c`: **117 120 LUT**, **234 240 FF**, **1 248 DSP48E2**, **144 BRAM36 (648 KB)** + **64 URAM**.

### 2.1. Vitis HLS Estimate vs Vivado Post-Route (`design_1_wrapper`, Rev. `2114917048`)

| Zasób / Metryka | Estymacja Vitis HLS 2025.1 | **Vivado 2025.1 Post-Route** | Utylizacja KV260 |
| :--- | :---: | :---: | :---: |
| **CLB LUTs** | `55 456` (`47.35%`) | **`26 504`** | **`22.63%`** |
| **CLB Registers (FF)** | `28 651` (`12.23%`) | **`20 233`** | **`8.64%`** |
| **DSP48E2** | `354` (`28.37%`) | **`548`** | **`43.91%`** |
| **Block RAM (`RAMB36`) / `URAM`** | `3 × BRAM_18K` / `0` | **`1 × RAMB36` / `0`** | **`0.69%` / `0.00%`** |
| **Timing (`100 MHz`, `10.0 ns`)** | Est. `6.408 ns` | **`WNS = +1.012 ns`**, `WHS = +0.014 ns` | **0 / 106 407 naruszeń** ($F_{\max} \approx 111.3\text{ MHz}$) |
| **Latencja rdzenia PL** | **`2 438` cykli (`24.38 µs`)** | **`24.38 µs`** *(deterministyczna)* | `preprocess 6.42` + `conv1 3.27` + `resA 3.27` + `resB 3.29` + `conv3/GAP 7.50` + `fc 0.52 µs` |
| **Moc (Vivado Power Routed)** | — | **`0.467 W`** *(`lob_inference_0`)* | Cały PL: `0.774 W`; cały SoC (+ PS8 `2.415 W`): `3.190 W` (`32.4 °C`) |

### 2.2. Pomiary na fizycznej płytce Kria KV260 (`1 000` okien NASDAQ `2020-01-30`)

| Konfiguracja na Kria KV260 (`PL0 = 99.999 MHz`, AXI `0xA0000000`) | Zgodność logitów / klas | Mediana | p95 | p99 | `std` | Speedup vs ARM PS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ARM Cortex-A53 PS** (`bench_kv260_cpp`, `g++ -O3` INT8) | `1000/1000` (`0 LSB`) | `561.55 µs` | `569.74 µs` | `579.71 µs` | `6.17 µs` | `1.00×` |
| **FPGA PL — C++ `/dev/mem` (sam rdzeń PL)** | **`1000/1000` (`0 LSB`)** | **`24.70 µs`** | **`24.72 µs`** | **`24.76 µs`** | `1.59 µs` | **`22.73×`** |
| **FPGA PS+PL — C++ `/dev/mem` (pełne MMIO 640 B + odczyt)** | **`1000/1000` (`0 LSB`)** | **`41.20 µs`** | **`41.24 µs`** | **`41.45 µs`** | `1.66 µs` | **`13.63×`** |
| **FPGA PL — Python PYNQ (polling `mmio.array`)** | **`1000/1000` (`0 LSB`)** | `51.11 µs` | `52.84 µs` | `64.99 µs` | `2.88 µs` | `10.99×` |
| **FPGA PS+PL — Python PYNQ (end-to-end MMIO)** | **`1000/1000` (`0 LSB`)** | `85.49 µs` | `88.48 µs` | `110.18 µs` | `4.82 µs` | `6.57×` |

> **Uwaga dot. błędu kompilatora Vitis HLS 2025.1 (`am_addmul_*_18ns`):**  
> Vitis HLS 2025.1 błędnie mapuje 18-bitowe mnożniki bez znaku ($\ge 2^{17}$, tutaj `CONV1_M[23] = 137 372`) na 18-bitowy port *signed* bloku `DSP48E2` (`wire signed [17:0] b = $unsigned(in2)`), odwracając znak na `-124 772`. Dyrektywa `#pragma HLS BIND_OP variable=prod op=mul impl=fabric` w [`hls/src/lob_arith.h`](src/lob_arith.h) eliminuje ten błąd i gwarantuje `100%` zgodności bitowej w C/RTL Co-Sim (`xsim`) oraz na fizycznym FPGA.

---

## 3. Instrukcja pełnej reprodukcji (Vitis/Vivado 2025.1 + Kria KV260)

### Krok A: Lokalna weryfikacja bit-exact C++ (bez Vitis HLS)
```bash
g++ -O3 -std=c++17 -Wno-unknown-pragmas -DMODEL_P50 -DARCH_LO \
    hls/src/lob_inference.cpp hls/tb/tb_lob_inference.cpp -o /tmp/tb_P50_LO
/tmp/tb_P50_LO hls/tb
```

### Krok B: Synteza Vitis HLS 2025.1 i eksport IP
```bash
# Domyślny złoty punkt Pareto: P50, LO-Arch, 100 MHz (xck26-sfvc784-2LV-c)
MODEL=P50 ARCH=ARCH_LO /tools/Xilinx/2025.1/Vitis/bin/vitis-run --mode hls --tcl hls/scripts/run_hls.tcl

# Opcjonalnie z C/RTL Co-Simulation (xsim):
MODEL=P50 ARCH=ARCH_LO RUN_COSIM=1 /tools/Xilinx/2025.1/Vitis/bin/vitis-run --mode hls --tcl hls/scripts/run_hls.tcl
```

### Krok C: Czysty build Vivado 2025.1 od zera (`.bit` + `.hwh` → `deploy_kv260/`)
```bash
# Ograniczenie do 1 wątku w podprocesach OOC chroni maszyny z 16 GB RAM przed OOM podczas syntezy
mkdir -p ~/.Xilinx/Vivado && echo "set_param general.maxThreads 1" > ~/.Xilinx/Vivado/Vivado_init.tcl
/tools/Xilinx/2025.1/Vivado/bin/vivado -mode batch -source hls/scripts/build_vivado_kv260.tcl
```

### Krok D: Wdrożenie i benchmark na fizycznej Kria KV260
```bash
# 1. Skopiuj wygenerowaną paczkę na Krię (np. przez bezpośredni kabel Ethernet w trybie 'shared')
scp -r deploy_kv260 ubuntu@<IP_KRII>:~/

# 2. Na Krii — załaduj bitstream przez PYNQ 3.x (ze źródłem środowiska XRT!) i zweryfikuj 1000/1000:
sudo bash -c '
source /etc/profile.d/xrt_setup.sh 2>/dev/null
source /opt/xilinx/xrt/setup.sh 2>/dev/null
source /etc/profile.d/pynq_venv.sh 2>/dev/null
/usr/local/share/pynq-venv/bin/python3 ~/deploy_kv260/pynq_kv260_bench.py \
    --bitstream ~/deploy_kv260/lob_kv260_P50.bit \
    --ip-name lob_inference_0 \
    --vec-in ~/deploy_kv260/vectors_P50_in.bin \
    --vec-ref ~/deploy_kv260/vectors_P50_ref.bin
'

# 3. Na Krii — natywny benchmark C++ (ARM Cortex-A53 PS vs FPGA PL /dev/mem):
cd ~/deploy_kv260/cpp_bench
g++ -O3 -DMODEL_P50 -DARCH_LO -Wno-unknown-pragmas -Isrc bench_kv260_cpp.cpp src/lob_inference.cpp -o bench_kv260
sudo ./bench_kv260 ../vectors_P50_in.bin ../vectors_P50_ref.bin
```

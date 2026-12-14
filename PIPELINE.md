# Potok danych, kompresja i wdrożenie na **Kria KV260** (Kroki 1–4)

## 1. Horyzont predykcji `H` i bezwyciekowa definicja etykiet

**`H`** to liczba przyszłych ticków w arkuszu zleceń, z których wyznaczamy etykietę ruchu ceny (`0 = Down (-1)`, `1 = Neutral (0)`, `2 = Up (+1)`). Zgodnie z Eq. (3) artykułu bazowego `LOB-FPGA` w trybie `smooth` liczymy wyłącznie przyszłe odchylenie względem bieżącej ceny $m(t)$:

$$\Delta m_H(t) = \frac{1}{H}\sum_{i=1}^{H} m(t+i) - m(t), \qquad y(t) = \begin{cases} 2\ (\text{Up}) & \Delta m_H(t) > \alpha(t) \\ 0\ (\text{Down}) & \Delta m_H(t) < -\alpha(t) \\ 1\ (\text{Neutral}) & |\Delta m_H(t)| \le \alpha(t) \end{cases}$$

> **Dlaczego odejmujemy $m(t)$, a nie średnią z przeszłości $m_{\text{past}}$?**  
> Symetryczna formuła $m_{\text{fut}} - m_{\text{past}} = (m_{\text{fut}} - m_t) + (m_t - m_{\text{past}})$ zaszywa w etykiecie znany już w chwili $t$ przeszły ruch ceny. Gdy model dostaje cechy momentum/odchylenia od średniej kroczącej, powstaje **target leakage** (sztucznie zawyżone Macro-F1 ~`0.72` mimo braku realnej predykcji przyszłości; po poprawce wynik spada o `-29` pkt). Formuła jednostronna $m_{\text{fut}} - m(t)$ eliminuje ten błąd.

| Wariant | Charakterystyka na NASDAQ LOB | Balans klas (`all5` test) | Siła sygnału (`corr(OBI_1)`) | Decyzja |
| :--- | :--- | :---: | :---: | :--- |
| **`H = 20`** | Krótki horyzont (kilka–kilkadziesiąt ms); sygnał arkusza najsilniejszy. | `22.8% / 54.3% / 22.9%` | **`+0.137`** | **Główny wariant roboczy** (`+6.9` pkt F1 vs `H=100` na NVDA). |
| **`H = 100`** | Horyzont z FI-2010; na 100× gęstszym NASDAQ sygnał mocno zanika. | `38.1% / 22.2% / 39.7%` *(NVDA)* | `+0.062` | Referencja dodatkowa (`--horizon 100`). |

---

## 2. Pełny schemat potoku (End-to-End Hardware–Software Co-Design)

```text
data/*.csv.gz (NASDAQ ITCH 5.0: 5 spółek × 2 dni: 2019-03-27, 2020-01-30)
  ├─▶ [KROK 1: Dane & Baseline FP32]
  │     ├── Filtr RTH (09:30–16:00, 0 NaN) + cumsum(-prev_mid)       [src/features.py]
  │     ├── Cechy przyczynowe: compact64 | full96 | raw40            [src/features.py]
  │     ├── Podział bez wycieku (85/15 + purge=T+H | test 2020)      [src/data.py]
  │     ├── Normalizacja przyczynowa: causal_rolling (W=5000)        [src/data.py]
  │     ├── Eksport .npz + loadery PyTorch / QKeras / XGBoost        [scripts/prepare_dataset.py, src/export_utils.py]
  │     └── Baseline FP32: Residual1DCNN (70.8k param.)              [src/models/cnn1d.py, src/train.py]
  │
  ├─▶ [KROK 2: Kompresja i porównanie narzędzi FPGA]
  │     ├── Coupled Structured Channel Pruning (P25/P50/P75/P87)     [src/pruning.py, scripts/run_pruning_sweep.py]
  │     ├── PTQ vs QAT (INT16/8/6/4) + Banker's rounding + BitExact  [src/quantization.py, scripts/run_quantization_study.py]
  │     └── Modele porównawcze: CompactMLP (hls4ml), XGBoost (Conifer)[src/models/mlp.py, src/train_xgb.py, scripts/run_stage23_baselines.py]
  │
  ├─▶ [KROK 3: Vitis HLS 2025.1 + Vivado 2025.1 Bitstream]
  │     ├── Eksport wag C++: hls/weights/weights_{P0,P50,P75}_int8.h [src/quantization.py]
  │     ├── Rdzeń HLS INT8 + workaround DSP48E2 18ns (BIND_OP fabric)[hls/src/lob_inference.cpp, lob_arith.h]
  │     ├── Weryfikacja C-Sim (1000/1000) + C/RTL Co-Sim xsim (0 LSB)[hls/tb/tb_lob_inference.cpp, hls/scripts/run_hls.tcl]
  │     └── Odtwarzalny Block Design + Post-Route Bitstream (.bit/.hwh)[hls/scripts/build_vivado_kv260.tcl]
  │
  └─▶ [KROK 4: Weryfikacja HIL i benchmark na fizycznej Kria KV260]
        ├── Python PYNQ Overlay: 1000/1000 (0 LSB), 85.49 µs PS+PL   [hls/scripts/pynq_kv260_bench.py]
        ├── Natywny C++ /dev/mem: 24.70 µs PL (p99 24.76 µs), 41.20 µs PS+PL [hls/tb/bench_kv260_cpp.cpp]
        └── Baseline ARM Cortex-A53 PS (g++ -O3): 561.55 µs → 22.73× speedup PL / 13.63× PS+PL
```

---

## 3. Kluczowe mechanizmy techniczne

### Krok 1 — Preprocessing bez wycieku (`src/features.py`, `src/data.py`)
1. **Filtracja RTH:** `timestamp_ns ∈ [34200e9, 57600e9]` daje **8 240 863** czystych wierszy (0 `NaN`, ściśle rosnące timestampy, 0 ujemnych spreadów).
2. **Rekonstrukcja ceny:** ponieważ `mid == 0.0`, ścieżkę względną odtwarzamy jako `cumsum(-prev_mid)` z wyzerowanym pierwszym skokiem po pre-markecie (`deltas[0] = 0.0`).
3. **Zestaw sprzętowy `compact64` (64 cechy, podzielne przez 8/16/32/64 pod Vitis HLS):**
   * `40` bazowych: wycentrowane `bid_price_1..10`, `ask_price_1..10`, `log1p(bid_volume_1..10)`, `log1p(ask_volume_1..10)`,
   * `5` jawnych spreadów L1–L5 (`ask_price_i - bid_price_i`),
   * `10` × OBI L1–L10: $(V_i^{bid} - V_i^{ask})/(V_i^{bid} + V_i^{ask})$,
   * `5` cech wolumenu skumulowanego: `log1p(CumV)` Bid/Ask dla L5 i L10 + `cum_obi_10`,
   * `4` krótkie różnice czasowe: `mid_diff_{1,5,10} / spread_1` + `log1p(dt_us)` (bez wolnych okien `w=50/100`).
4. **Protokół anty-leakage:** `2019-03-27` dzielony chronologicznie 85%/15% z przerwą **`purge = T + H`** (`30` ticków, weryfikowane asercją `train_end + H < val_start - T + 1`), `train_stride = 5` (tłumi autokorelację okien), test wyłącznie na niezależnym dniu `2020-01-30`. Próg etykiet $\alpha(t) = 0.15 \cdot \text{EMA}_{100}(\text{spread}_1)$ jest w 100% przyczynowy.
5. **Przyczynowa normalizacja krocząca (`causal_rolling`, `W = 5000`):** liczy średnią i odchylenie wyłącznie z ostatnich `5000` ticków bieżącej sesji (warmup 500 ticków, clipping `[-10, 10]`). Eliminuje *covariate shift* między 2019 a 2020 (skok Test Macro-F1 `Residual1DCNN` z `0.3595` do **`0.4527`**, `+9.32` pkt).

### Krok 2 — Kompresja pod FPGA (`src/pruning.py`, `src/quantization.py`)
1. **Coupled Structured Channel Pruning:** usuwanie całych kanałów wg normy $L_1$ filtrów po złożeniu z BatchNorm, ze wspólną maską dla sprzężonej gałęzi rezydualnej (`conv1` + `res_conv_b`), zachowując podzielność szerokości przez 8/16 (`P50`: `32/64/32` $\rightarrow$ `-70%` MAC; `P75`: `16/32/16` $\rightarrow$ `-90%` MAC) + 12 epok recovery fine-tuningu.
2. **Pełny potok QAT INT8 (1:1 z S. Liu 2026):**
   * Fuzja `Conv1d-BatchNorm1d`,
   * Kwantyzacja wejścia **per-channel** z wchłonięciem skal $s_{\text{in}}[c]$ w wagi `Conv1` ($W_{\text{eff}}[o,c,k] = s_{\text{in}}[c] W[o,c,k]$),
   * Wagi per-output-channel symetryczne `[-127, 127]`, aktywacje ReLU asymetryczne `[0, 255]`, `res_conv_b`/`fc2` symetryczne `[-127, 127]`,
   * Wyrównanie skal na dodawaniu rezydualnym (`ADD_M_ID`, `ADD_M_CB`, Eq. 11),
   * **Banker's rounding** (`round-half-to-even`, `FRAC_BITS = 24`) oraz dokładne dzielenie GAP przez `10` (Algorytm 1),
   * Selekcja modelu i finalna ewaluacja w **100% całkowitoliczbowym symulatorze `BitExactIntegerCNN`** (wyłączone TF32 na GPU).

### Kroki 3–4 — Akcelerator Vitis HLS, Vivado Post-Route i weryfikacja na Kria KV260 (`hls/`)
1. **6-stopniowy bezgałęziowy potok INT8 (`hls/src/lob_inference.cpp`):** fuzja `res_conv_b + res_add` oraz `conv3 + GAP` usuwa 2 bufory pośrednie; wszystkie wagi i aktywacje rezydują on-chip (zero DDR4 = `2 438` cykli = **`24.38 µs`** @ 100 MHz, $\sigma = 0$).
2. **Obejście błędu Vitis HLS 2025.1 (`hls/src/lob_arith.h`):** użycie `#pragma HLS BIND_OP variable=prod op=mul impl=fabric` w `mul_acc_pos_mult` zapobiega wadliwemu mapowaniu 18-bitowego mnożnika bez znaku (`CONV1_M[23] = 137 372`) na 18-bitowy port *signed* bloku `DSP48E2` (`am_addmul_22s_22s_18ns`).
3. **Weryfikacja wielopoziomowa (`0 LSB` na każdym etapie):** C++ `g++ -O3` (`1000/1000`), Vitis HLS C-Sim (`1000/1000`), Vitis HLS C/RTL Co-Sim `xsim` (`10/10`), Vivado Post-Route (`26 504` LUT / `22.63%`, `20 233` FF / `8.64%`, `548` DSP48E2 / `43.91%`, `1` RAMB36 / `0.69%`, `WNS = +1.012 ns`, `0.467 W` dynamicznie dla `lob_inference_0`) oraz **fizyczna Kria KV260 (`1000 / 1000`, `max |diff| = 0 LSB`)**.
4. **Wyniki czasowe na fizycznym układzie SoC Kria KV260:**
   * ARM Cortex-A53 PS (`g++ -O3` INT8): **`561.55 µs`** (mediana), `579.71 µs` (`p99`),
   * FPGA PL (natywny C++ `/dev/mem` @ `0xA0000000`): **`24.70 µs`** (mediana), **`24.76 µs`** (`p99`, `p99/med = 1.002×`) — **`22.73×` szybciej** niż ARM PS,
   * FPGA PS+PL (natywny C++ `/dev/mem` z pełnym zapisem 640 B AXI4-Lite): **`41.20 µs`** (mediana), **`41.45 µs`** (`p99`) — **`13.63×` szybciej** niż ARM PS, **`5.00×` / `15.22×` (p99) szybciej** niż RTX 3050,
   * FPGA PS+PL (Python PYNQ Overlay): **`85.49 µs`** (mediana), `110.18 µs` (`p99`).

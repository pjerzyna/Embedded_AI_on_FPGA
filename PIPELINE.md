# Potok danych, kompresja i akceleracja FPGA (Kroki 1–3 pod **Kria KV260**)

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
  └─▶ [KROK 3: Vitis HLS & wdrożenie na Kria KV260 (XCK26)]
        ├── Eksport wag C++: hls/weights/weights_{P0,P50,P75}_int8.h [src/quantization.py]
        ├── Rdzeń HLS INT8 (LO-Arch / Mixed-Folding, AXI4-Lite CTRL) [hls/src/lob_inference.cpp, lob_arith.h]
        ├── Weryfikacja bit-exact (1000 próbek 2020 -> 0 LSB błędu)  [hls/tb/generate_vectors.py, tb_lob_inference.cpp]
        └── Synteza Vitis HLS + benchmark ARM PS vs FPGA PL (PYNQ)   [hls/scripts/run_hls.tcl, pynq_kv260_bench.py]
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

### Krok 3 — Akcelerator Vitis HLS (`hls/`)
1. **6-stopniowy bezgałęziowy potok INT8 (`hls/src/lob_inference.cpp`):** fuzja `res_conv_b + res_add` oraz `conv3 + GAP` usuwa 2 bufory pośrednie; wszystkie wagi i aktywacje rezydują w on-chip BRAM/rejestrach (zero DDR4 = deterministyczna latencja, $\sigma = 0$).
2. **Dwa tryby syntezy:** `ARCH_LO` (w pełni rozwinięte wewnętrzne MAC, `PIPELINE II=1`, szac. `~10–20 µs` na Kria KV260) oraz `ARCH_MIXED` (składanie cykliczne pod wielostrumieniowość).
3. **Weryfikacja bit-exact (`hls/tb/tb_lob_inference.cpp`):** wszystkie 6 konfiguracji (`P0/P50/P75 × LO/MIXED`) przeszły test przeciwko `BitExactIntegerCNN` z wynikiem **`1000 / 1000` (`0 LSB` błędu)**.

# Embedded AI (AGH) — Predykcja LOB na SoC FPGA (**Kria KV260**)

Przegląd aktualnie wytrenowanych modeli (stan po **Kroku 1 — Baseline FP32**, przed Krok 2: Pruning + PTQ/QAT).  
Szczegóły potoku danych i protokołu bez wycieku znajdują się w [PIPELINE.md](PIPELINE.md).

---

## 1. Zestawienie wytrenowanych sieci i modeli (`checkpoints/`)

| Model / plik | Architektura | Rozmiar pliku | Parametry / Struktura | Szac. wagi INT8 | Dane / Protokół | Val Macro-F1 | Test Macro-F1 (Acc) |
| :--- | :--- | ---: | ---: | ---: | :--- | :---: | :---: |
| **`checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt`** | `Residual1DCNN` (`10×64`) | `296.9 KB` | **70 851** | **~69.2 KB** | `all5`, `H=20`, cross-day `2019→2020`, `causal_rolling`, czysta etykieta | **`0.5477`** | **`0.4527`** (`49.5%`) |
| `checkpoints/all5_2days_deep_gated_mlp_noleak.pt` *(poprawiony)* | `LOBDeepGatedNet` (`d=320`, 3 bloki) | `8.8 MB` | **2 274 259** | **~2.17 MB** | `all5`, `H=20`, 10 sesji `70/15/15`, **bez wycieku** (`m_fut - m_t`) | `0.4219` | **`0.4274`** (`65.2%`) *(2019: `0.455`, 2020: `0.391`)* |
| `checkpoints/all5_deep_gated_mlp.pt` *(oryginał z wyciekiem)* | `LOBDeepGatedNet` (`d=320`, 3 bloki) | `8.73 MB` | 2 273 747 | ~2.17 MB | `all5`, `H=20`, `70/15/15`, **wyciek** (`m_fut - m_past` vs `dev_ma_20`)* | — | `0.7169` (`74.0%`)* |
| `checkpoints/all5_mlp.pt` | `MLP` (`22→128→64→32→3`) | `57.6 KB` | **13 424** | **~13.1 KB** | `all5`, `H=10`, `threshold=0.0` | — | *brak metryk w pliku* |
| `checkpoints/xgboost/xgb_all5_compact64_last_plus_stats_H20_roll5k.json` | `XGBoost` (`depth=5`, 192 cechy) | `3.47 MB` | **900 drzew** (54 530 węzłów) | — *(LUT w Conifer)* | `all5`, `H=20`, cross-day `2019→2020`, `causal_rolling` | `0.5369` | `0.4318` (`52.4%`) |
| `checkpoints/benchmark_3way/cnn1d_all5_compact64_causal_ema_H20_b3w_reg.pt` | `Residual1DCNN` (`10×64`) | `297.6 KB` | 70 851 | ~69.2 KB | `all5`, `H=20`, cross-day, `train_zscore` | `0.5469` | `0.3595` (`35.8%`) |
| `checkpoints/benchmark_3way/cnn1d_NVDA_{raw40,compact64,full96}_...pt` | `Residual1DCNN` (ablacja cech) | `275–319 KB` | 66 243 – 76 995 | 64.7 – 75.2 KB | `NVDA`, `H=20`, cross-day, `train_zscore` | `0.447–0.462` | `0.322–0.410` |
| `checkpoints/baseline/cnn1d_NVDA_full96_causal_ema_H{20,100}.pt` | `Residual1DCNN` (`H=20` vs `H=100`) | `318.8 KB` | 76 995 | ~75.2 KB | `NVDA`, `H=20` / `H=100`, cross-day, `train_zscore` | `0.405` / `0.366` | `0.396` / `0.327` |

*\*Skąd różnica `0.7169 → 0.4274` (`-28.95` pkt Macro-F1)? W oryginalnym treningu `LOBDeepGatedNet` użyto symetrycznej etykiety `smooth` z DeepLOB: $m_{\text{fut}} - m_{\text{past}} = (m_{\text{fut}} - m_t) + (m_t - m_{\text{past}})$, jednocześnie podając sieci na wejściu cechę `dev_ma_20` $= (m_t - m_{\text{past}})/\text{spread}_t$. Model otrzymywał więc na wejściu gotową połowę zmiennej docelowej (ruch z przeszłości, którego nie da się zmonetyzować po chwili $t$ — klasyczny **target leakage** opisany w literaturze, m.in. Briola et al. 2025). Po zmianie samej definicji celu na czysto przyszłościową $m_{\text{fut}} - m_t$ (Eq. 3 z artykułu bazowego `LOB-FPGA`, bez ważenia klas) wynik spadł do realnego `0.4274`.*

---

## 2. Krótka charakterystyka kandydatów

* **`Residual1DCNN` (`cnn1d_all5_compact64_..._roll5k.pt`):** 1:1 architektura z artykułu bazowego S. Liu (`Conv1 → ResBlock → Conv3 → GAP → FC1 → FC2`, samo `ReLU`, bez Softmaxa). Najwyższe Macro-F1 (`0.5477` Val, `0.4527` w trudniejszym teście cross-day `2019→2020`), **32× mniej parametrów** niż `LOBDeepGatedNet`, gotowa pod fuzję `Conv-BN-ReLU` i QAT INT8.
* **`LOBDeepGatedNet` (`all5_2days_deep_gated_mlp_noleak.pt`):** ciężka sieć `SwiGLU + SE` (`2.27M` param., `~2.26M` MAC, aktywacje `SiLU` i `Sigmoid`). Po usunięciu przecieku etykiety osiąga `0.4274` Macro-F1 (`65.2%` Acc, bo bez wag klas preferuje klasę `Neutral` z czułością `94.1%`, a dla `Down/Up` ma czułość tylko `14–19%`). Zbyt duża i nieprzyjazna sprzętowo (nieliniowości `exp()`) pod mikrosekundowy akcelerator on-chip.
* **`all5_mlp.pt` (`MLP`):** mikroskopijny model (`13.4k` param., ~13 KB INT8), dobry punkt wyjścia dla szybkiego porównania w `hls4ml`, ale bez okna czasowego `T=10` i bez cech pochodnych.
* **`XGBoost` (`xgb_all5_..._roll5k.json`):** mocna referencja tabelaryczna (`0.4318` Test F1) gotowa pod `Conifer`, lecz przy 900 drzewach (54.5k węzłów) wymaga przycięcia (np. ≤50–100 drzew `depth=3–4`), by zmieścić się w LUT FPGA.

---

## 3. Podsumowanie — co najlepiej wdrożyć na **Kria KV260** i dlaczego?

Docelowa platforma: **AMD/Xilinx Kria KV260 (`XCK26`)** — **117 120 LUT**, **1 248 DSP48E2**, **144 BRAM36 (~648 KB)** + **64 URAM (~2.25 MB)** + Quad ARM Cortex-A53 (PYNQ).

**Jednoznacznie najlepszym kandydatem na główny akcelerator FPGA jest `Residual1DCNN` (`cnn1d_all5_compact64_causal_ema_H20_roll5k.pt`):**

1. **Wygrywa jakościowo po usunięciu wycieku:** osiąga **`0.4527` Test Macro-F1** w trudnym teście cross-day (`2020-01-30`), przewyższając zarówno `XGBoost` (`0.4318`), jak i **32× większy** `LOBDeepGatedNet` bez wycieku (`0.4274` łącznie / `0.3913` na `2020-01-30`).
2. **Wchodzi w całości do BRAM36 na Kria KV260 (zero DDR4 = zero jittera):** wagi INT8 to tylko **~69.2 KB** (**<11% BRAM36** na KV260; po pruningu w Kroku 2 ~20–40 KB), podczas gdy `LOBDeepGatedNet` (~2.17 MB w INT8) w ogóle nie mieści się w BRAM36 (648 KB).
3. **Na Kria KV260 zmieści się w pełni rozwinięty, mikrosekundowy `LO-Arch`:** układ `XCK26` ma **1 248 DSP48E2** i **117k LUT** — przy 64 kanałach wejściowych (`compact64` podzielne przez 8/16) i samym `ReLU` cały model zmieści się w pełnym rozwinięciu z deterministyczną latencją **<57 µs** (znacznie poniżej mediany odstępu między tickami NASDAQ).
4. **Warianty poboczne do raportu (zgodnie z wytycznymi promotora):** lekki **`MLP`** (`hls4ml`) oraz przycięty **`XGBoost`** (`Conifer`) — jako porównanie narzędzi na tej samej płytce Kria KV260 (PS ARM Cortex-A53 vs PL FPGA).

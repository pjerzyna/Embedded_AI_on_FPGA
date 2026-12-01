# Embedded AI (AGH) — Predykcja LOB na SoC FPGA

Przegląd aktualnie wytrenowanych modeli (stan po **Kroku 1 — Baseline FP32**, przed Krok 2: Pruning + PTQ/QAT).  
Szczegóły potoku danych i protokołu bez wycieku znajdują się w [PIPELINE.md](PIPELINE.md).

---

## 1. Zestawienie wytrenowanych sieci i modeli (`checkpoints/`)

| Model / plik | Architektura | Rozmiar pliku | Parametry / Struktura | Szac. wagi INT8 | Dane / Protokół | Val Macro-F1 | Test Macro-F1 (Acc) |
| :--- | :--- | ---: | ---: | ---: | :--- | :---: | :---: |
| **`checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt`** | `Residual1DCNN` (`10×64`) | `296.9 KB` | **70 851** | **~69.2 KB** | `all5`, `H=20`, cross-day `2019→2020`, `causal_rolling` | **`0.5477`** | **`0.4527`** (`49.5%`) |
| `checkpoints/all5_deep_gated_mlp.pt` | `LOBDeepGatedNet` (`d=320`, 3 bloki) | `8 943.3 KB` (`8.73 MB`) | **2 273 747** | **~2 220.5 KB** (`2.17 MB`) | `all5`, `H=20`, chronolog. `70/15/15` | — | `0.7169` (`74.0%`)* |
| `checkpoints/all5_mlp.pt` | `MLP` (`22→128→64→32→3`) | `57.6 KB` | **13 424** | **~13.1 KB** | `all5`, `H=10`, `threshold=0.0` | — | *brak metryk w pliku* |
| `checkpoints/xgboost/xgb_all5_compact64_last_plus_stats_H20_roll5k.json` | `XGBoost` (`depth=5`, 192 cechy) | `3 556.2 KB` (`3.47 MB`) | **900 drzew** (54 530 węzłów) | — *(LUT w Conifer)* | `all5`, `H=20`, cross-day `2019→2020`, `causal_rolling` | `0.5369` | `0.4318` (`52.4%`) |
| `checkpoints/benchmark_3way/cnn1d_all5_compact64_causal_ema_H20_b3w_reg.pt` | `Residual1DCNN` (`10×64`) | `297.6 KB` | 70 851 | ~69.2 KB | `all5`, `H=20`, cross-day, `train_zscore` | `0.5469` | `0.3595` (`35.8%`) |
| `checkpoints/benchmark_3way/cnn1d_NVDA_{raw40,compact64,full96}_...pt` | `Residual1DCNN` (ablacja cech) | `275–319 KB` | 66 243 – 76 995 | 64.7 – 75.2 KB | `NVDA`, `H=20`, cross-day, `train_zscore` | `0.447–0.462` | `0.322–0.410` |
| `checkpoints/baseline/cnn1d_NVDA_full96_causal_ema_H{20,100}.pt` | `Residual1DCNN` (`H=20` vs `H=100`) | `318.8 KB` | 76 995 | ~75.2 KB | `NVDA`, cross-day, `train_zscore` | `0.405` / `0.366` | `0.396` / `0.327` |

*\*Wynik `0.7169` dla `all5_deep_gated_mlp.pt` pochodzi ze splitu `70/15/15`, w którym zbiór treningowy obejmuje ten sam dzień sesyjny co test (brak 10-miesięcznego przesunięcia reżimu jak w naszym rygorystycznym teście `2019-03-27 → 2020-01-30`).*

---

## 2. Krótka charakterystyka kandydatów

* **`Residual1DCNN` (`cnn1d_all5_compact64_..._roll5k.pt`):** 1:1 architektura z artykułu bazowego S. Liu (`Conv1 → ResBlock → Conv3 → GAP → FC1 → FC2`, bez Softmaxa). Najlepsza jakość w uczciwym teście cross-day (`0.4527` F1), czysto równoległy przepływ bez rekurencji, fuzja `Conv-BN-ReLU` i `FloatFunctional` gotowe pod QAT INT8 i Vitis HLS.
* **`all5_deep_gated_mlp.pt` (`LOBDeepGatedNet`):** ciężki model GPU/serwerowy (31× więcej parametrów niż `Residual1DCNN`), używa 105 cech + embeddingu spółki i bloków z bramkowaniem (nieliniowości kosztowne sprzętowo). Dobre odniesienie jakościowe (heavyweight baseline), ale niepraktyczny dla małego FPGA on-chip.
* **`all5_mlp.pt` (`MLP`):** mikroskopijny model (`13.4k` param., idealny pod szybki prototyp w `hls4ml`), ale korzysta tylko z 22 cech jednego kroku bez okna czasowego `T=10` i bez cech pochodnych (OBI/wolumeny) oraz nie ma zapisanej ewaluacji na naszym wspólnym splicie.
* **`XGBoost` (`xgb_all5_..._roll5k.json`):** bardzo silna referencja tabelaryczna (`0.4318` Test F1) gotowa w formacie `.json` dla `Conifer`, jednak w obecnej wersji ma 900 drzew (54,5 tys. węzłów), co bez mocnego przycięcia (np. do ≤50–100 drzew `depth=3–4`) przekroczy budżet LUT mniejszego FPGA.

---

## 3. Podsumowanie — co najlepiej wdrożyć na FPGA i dlaczego?

**Zdecydowanie najlepszym kandydatem na główny akcelerator FPGA jest `Residual1DCNN` (`cnn1d_all5_compact64_causal_ema_H20_roll5k.pt`).**

1. **Mieści się w całości w pamięci on-chip BRAM (zero DDR4 = zero jittera):** ~**69.2 KB** wag w INT8 (a po pruningu kanałów w Kroku 2 jeszcze mniej — ok. 20–40 KB) zajmuje ułamek BRAM nawet mniejszej płytki **AUP-ZU3** (~945 KB BRAM36, 70.5k LUT, 360 DSP), podczas gdy `all5_deep_gated_mlp.pt` (~2.17 MB w INT8) w ogóle się w niej nie mieści.
2. **Najwyższa jakość na uczciwym teście międzydniowym:** bije `XGBoost` o `+2.09` pkt Test Macro-F1 (`0.4527` vs `0.4318`) przy zachowaniu bardzo dobrze zbalansowanej kalibracji wszystkich 3 klas.
3. **Architektura skrojona pod Vitis HLS i INT8:** wymiar wejścia `64` i kanały `64/128` dzielą się przez `8` i `16` (*mixed-factor folding* bez narzutu multiplekserów), połączenie rezydualne zapewnia odporność na kwantyzację INT8, a brak Softmaxa i operacji rekurencyjnych gwarantuje deterministyczną, mikrosekundową latencję.
4. **Modele uzupełniające do porównania w raporcie:** lekki **`MLP`** (`hls4ml`, ok. 13–20k param. przetrenowany na `compact64`) oraz przycięty **`XGBoost`** (`Conifer`, ~50–100 drzew `depth=4`) — jako poboczne warianty porównawcze narzędzi zgodnie z wytycznymi promotora.

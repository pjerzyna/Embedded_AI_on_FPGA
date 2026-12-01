# Protokół danych, cechy i zaimplementowany potok ML (Krok 1 — Baseline pod Kria KV260)

## 1. Horyzont predykcji `H`: `H = 20` vs `H = 100`

**`H`** to liczba przyszłych ticków w arkuszu zleceń, z których wyznaczamy etykietę ruchu ceny (`0 = Down (-1)`, `1 = Neutral (0)`, `2 = Up (+1)`). W trybie `smooth` (Eq. 3 artykułu bazowego `LOB-FPGA`):

$$\Delta m_H(t) = \frac{1}{H}\sum_{i=1}^{H} m(t+i) - m(t), \qquad y(t) = \begin{cases} 2\ (\text{Up}) & \Delta m_H(t) > \alpha(t) \\ 0\ (\text{Down}) & \Delta m_H(t) < -\alpha(t) \\ 1\ (\text{Neutral}) & |\Delta m_H(t)| \le \alpha(t) \end{cases}$$

> **Dlaczego odejmujemy $m(t)$, a nie średnią z przeszłości $m_{\text{past}}$?**  
> Symetryczna formuła $m_{\text{fut}} - m_{\text{past}} = (m_{\text{fut}} - m_t) + (m_t - m_{\text{past}})$ zaszywa w etykiecie znany już w chwili $t$ przeszły ruch ceny. Gdy model dostaje na wejściu cechy momentum/odchylenia od średniej kroczącej, powstaje **target leakage** (sztucznie zawyżone Macro-F1 ~`0.72` mimo braku realnej predykcji przyszłości). Formuła jednostronna $m_{\text{fut}} - m(t)$ eliminuje ten błąd.

| Wariant | Charakterystyka na NASDAQ LOB | Balans klas (`all5` test) | Siła sygnału (`corr(OBI_1)`) | Decyzja |
| :--- | :--- | :---: | :---: | :--- |
| **`H = 20`** | Krótki horyzont (kilka–kilkadziesiąt ms); zgodny z checkpointem `all5_deep_gated_mlp.pt`. | `22.8% / 54.3% / 22.9%` | **`+0.137`** | **Główny wariant roboczy** (wygrał z `H=100` na NVDA o `+6.9` pkt F1). |
| **`H = 100`** | Horyzont z FI-2010; na 100× gęstszym NASDAQ sygnał arkusza mocno zanika. | `38.1% / 22.2% / 39.7%` *(NVDA)* | `+0.062` | Referencja dodatkowa (obsługiwana parametrem `--horizon 100`). |

---

## 2. Schemat potoku i struktura kodu

```text
data/*.csv.gz (5 spółek × 2 dni: 2019-03-27, 2020-01-30)
  ├─▶ Filtr RTH (09:30–16:00) + cumsum(-prev_mid)        [src/features.py]
  ├─▶ Cechy przyczynowe: compact64 | full96 | raw40      [src/features.py]
  ├─▶ Cache per (spółka, dzień) -> cache/*.npz           [src/data.py]
  ├─▶ Podział bez wycieku (85/15 + purge=T+H | test 2020)[src/data.py]
  ├─▶ Normalizacja: causal_rolling (W=5000)              [src/data.py]
  ├─▶ Zero-copy okna (10, N) + eksport .npz              [scripts/prepare_dataset.py, src/export_utils.py]
  └─▶ Trening & ewaluacja:
        ├── Residual1DCNN (PyTorch, gotowy pod QAT/HLS)  [src/models/cnn1d.py, src/train.py]
        ├── XGBoost GPU (eksport .json pod Conifer)      [src/train_xgb.py]
        └── Loadery pod QKeras / hls4ml (Sequence/NumPy) [src/export_utils.py]
```

---

## 3. Zaimplementowane mechanizmy (bez wycieku danych)

1. **Filtracja RTH (`src/features.py`):** wycina pre-market i after-hours (`timestamp_ns ∈ [34200e9, 57600e9]`). Daje **8 240 863** czystych wierszy: **0 `NaN`**, ściśle rosnące timestampy, 0 odwróconych spreadów.
2. **Rekonstrukcja ścieżki ceny (`reconstruct_price_path`):** ponieważ ceny są wycentrowane (`mid == 0.0`), ścieżkę ceny odtwarzamy jako `cumsum(-prev_mid)` z wyzerowanym pierwszym krokiem RTH (`deltas[0] = 0.0`).
3. **Zestawy cech (wyłącznie przyczynowe, używają danych $\le t$):**
   * **`compact64` (oficjalny standard pod FPGA — podzielny przez 8/16/32/64):**
     * `40` bazowych: wycentrowane `bid_price_1..10`, `ask_price_1..10`, `log1p(bid_volume_1..10)`, `log1p(ask_volume_1..10)`,
     * `5` jawnych spreadów L1–L5 (`ask_price_i - bid_price_i`),
     * `10` × OBI L1–L10: $(V_i^{bid} - V_i^{ask})/(V_i^{bid} + V_i^{ask})$,
     * `5` cech wolumenu skumulowanego: `log1p(CumV)` Bid/Ask dla L5 i L10 + `cum_obi_10`,
     * `4` krótkie różnice czasowe: `mid_diff_{1,5,10} / spread_1` + `log1p(dt_us)` (brak wolnych okien `w=50/100`).
   * **`raw40`** (40 surowych poziomów) oraz **`full96`** (96 rozszerzonych cech mikrostrukturalnych) — do ablacji.
4. **Protokół podziału i etykietowania (`build_datasets`):**
   * **Train / Val:** dzień `2019-03-27`, podział chronologiczny **85% / 15%** bez `shuffle`, z buforem **`purge = T + H`** (`30` ticków dla `T=10, H=20`) weryfikowanym asercją `train_end + H < val_start - T + 1`.
   * **Test:** osobny dzień `2020-01-30` (3,37 mln próbek dla `all5`), oceniany jednorazowo na najlepszym checkpoincie z walidacji.
   * **Próg etykiet (`causal_ema`):** $\alpha(t) = 0.15 \cdot \text{EMA}_{100}(\text{spread}_1)$ — w 100% przyczynowy, adaptuje się do zmiany spreadu (alternatywnie `--threshold-mode train_mean`).
   * **Subsampling treningowy (`--train-stride 5`):** ogranicza nadmiarowość sąsiednich nakładających się okien, eliminuje overfitting i przyspiesza trening 5× (`val` i `test` zawsze pełne, `eval_stride = 1`).
5. **Ściśle przyczynowa normalizacja krocząca (`--norm-mode causal_rolling`, `W = 5000`):**
   * Dla każdego ticka `t` liczy średnią i odchylenie standardowe wyłącznie z poprzednich `W = 5000` ticków bieżącej sesji (warmup 500 ticków od 09:30, clipping Z-score `[-10, 10]`).
   * Eliminuje *covariate shift* między `2019-03-27` a `2020-01-30` (spready 2–3× szersze, wolumeny 2–3× niższe w 2020 r.), bez żadnego wycieku z przyszłości.
   * Dostępne też warianty `train_zscore` (zamrożony z 2019) oraz `causal_expanding` (prefiks sesji `[0..t]`).
6. **Uniwersalny eksport i loadery (`scripts/prepare_dataset.py`, `src/export_utils.py`):**
   * Jeden bezwyciekowy plik `.npz` (tryb `compact` zero-copy lub `windows` `(N, 10, C)`) ładowany 1 linijką do **PyTorch** (`load_for_pytorch`), **QKeras/`hls4ml`** (`load_for_keras`) i **XGBoost/`Conifer`** (`load_for_xgboost`).
7. **Modele bazowe:**
   * **`Residual1DCNN`** (`src/models/cnn1d.py`): dokładna architektura z artykułu S. Liu (`Conv1 → ResBlock → Conv3 → GAP → FC1 → FC2`, bez Softmaxa; **70 851 param.** dla `compact64`, ~69 KB INT8), z `FloatFunctional` i `fuse_for_quantization()`, trenowana z `FocalLoss (γ=2.0)`, `class_weight=sqrt`, `weight_decay=1e-3`, `lr=5e-4`.
   * **`XGBoost`** (`src/train_xgb.py`): `max_depth=5`, `class_weight=sqrt`, zapisywany do `.json` pod `Conifer`.

---

## 4. Aktualny punkt bazowy FP32 (wyjście pod Krok 2: Pruning + PTQ vs QAT)

Wyniki na **`all5`** (`AAPL, AMZN, MSFT, NVDA, TSLA`), **`compact64`**, **`H = 20`**, test `2020-01-30` (3 366 456 próbek):

| Model | Normalizacja | Val Macro-F1 (`2019`) | **Test Macro-F1 (`2020`)** | Test Acc | Artefakt |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `XGBoost (win3x)` | `train_zscore` | `0.5411` | `0.3763` | `37.34%` | `checkpoints/xgboost/...b3w.json` |
| `Residual1DCNN` | `train_zscore` | `0.5469` | `0.3595` | `35.76%` | `checkpoints/benchmark_3way/...pt` |
| `XGBoost (win3x)` | `causal_rolling (W=5000)` | `0.5369` | **`0.4318`** | `52.40%` | `checkpoints/xgboost/...roll5k.json` |
| **`Residual1DCNN`** | **`causal_rolling (W=5000)`** | **`0.5477`** | **`0.4527`** | **`49.49%`** | `checkpoints/fp32_ready/cnn1d_all5_compact64_causal_ema_H20_roll5k.pt` |

**Najważniejsze ustalenie:** zamrożony Z-score z 2019 powodował załamanie recall klasy `Neutral` na `2020-01-30` (`74.7% → 17.3%`). Wprowadzenie przyczynowego `causal_rolling (W=5000)` podniosło Test Macro-F1 `Residual1DCNN` o **`+9.32` pkt proc.** (`0.3595 → 0.4527`), dając stabilny, dobrze skalibrowany model FP32 przewyższający `XGBoost` i gotowy do kompresji sprzętowej w Kroku 2.

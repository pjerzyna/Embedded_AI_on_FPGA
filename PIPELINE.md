# Protokół danych, horyzonty `H` i zaimplementowany potok ML

## 1. Czym jest `H`, `H = 20` oraz `H = 100`?

**`H` (prediction horizon)** to liczba przyszłych zdarzeń w arkuszu zleceń (**ticków**, nie sekund!), na podstawie których wyznaczamy etykietę kierunku ruchu ceny (`-1` spadek, `0` brak zmiany, `+1` wzrost) dla chwili `t`.

Zgodnie z protokołem FI-2010 (Eq. 3 artykułu bazowego `LOB-FPGA`) w trybie `smooth` porównujemy **średnią przyszłą cenę z kolejnych `H` ticków** z bieżącą ceną `m(t)`:

$$\Delta m_H(t) = \frac{1}{H}\sum_{i=1}^{H} m(t+i) - m(t)$$

* `Up (+1)` gdy $\Delta m_H(t) > \alpha$,
* `Down (-1)` gdy $\Delta m_H(t) < -\alpha$,
* `Neutral (0)` gdy $|\Delta m_H(t)| \le \alpha$.

| Wariant | Co oznacza w praktyce na naszych danych NASDAQ | Plusy | Minusy |
| :--- | :--- | :--- | :--- |
| **`H = 20`** | Predykcja średniego ruchu ceny na **20 kolejnych ticków** do przodu (kilka–kilkadziesiąt ms). | Silniejszy sygnał mikrostrukturalny z arkusza (`corr(OBI_1)` $\approx +0.14$); bezpośrednio porównywalny z checkpointem `all5_deep_gated_mlp.pt`. | Dominacja klasy `Neutral` (~56–73% przy $\alpha = 0.15 \cdot \text{spread}$) i większy szum pojedynczych zleceń. |
| **`H = 100`** | Predykcja na **100 kolejnych ticków** do przodu (jak w artykule bazowym na FI-2010). | Bardzo równy balans klas (~35% / 30% / 35%), zbliżony do FI-2010 (`39% / 22% / 38%`). | Na gęstych danych NASDAQ (~100× więcej ticków/dzień niż FI-2010) korelacja z bieżącym arkuszem spada ponad 2× (`corr(OBI_1)` $\approx +0.06$) — trudniejsze uogólnianie. |

---

## 2. Zaimplementowane mechanizmy i potok (krok po kroku)

```text
CSV.GZ (NASDAQ)
  └─▶ 1. Filtr RTH (09:30–16:00)                   [src/features.py]
  └─▶ 2. Rekonstrukcja ceny: cumsum(-prev_mid)     [src/features.py]
  └─▶ 3. Cechy przyczynowe (full96 lub raw40)      [src/features.py]
  └─▶ 4. Cache per (spółka, dzień) -> cache/*.npz  [src/data.py]
  └─▶ 5. Podział bez wycieku + purge = T + H       [src/data.py]
  └─▶ 6. Etykiety (smooth/step, próg przyczynowy)  [src/data.py]
  └─▶ 7. Per-stock Z-score (fit WYŁĄCZNIE train)   [src/data.py]
  └─▶ 8. Zero-copy okna (10, N) -> DataLoader      [src/data.py]
  └─▶ 9. Residual1DCNN + FocalLoss -> Val -> Test  [src/models/cnn1d.py, src/train.py]
```

### Kluczowe mechanizmy (dlaczego tak, a nie inaczej)
1. **Filtracja RTH (`src/features.py`):** wycina pre-market i after-hours (`timestamp_ns` w `[34200e9, 57600e9]`). Daje **0 `NaN`**, ściśle rosnące znaczniki czasu i brak odwróconych spreadów.
2. **Rekonstrukcja ceny (`reconstruct_price_path`):** ponieważ `mid == 0.0` (ceny są wycentrowane), ścieżkę względną odtwarzamy jako `cumsum(-prev_mid)` z wyzerowanym pierwszym krokiem RTH (`deltas[0] = 0.0`, bez skoku z pre-marketu).
3. **Ściśle przyczynowe cechy (`full96` / `raw40`):** każda cecha w chwili `t` używa wyłącznie danych $\le t$. Wymiar `96` jest podzielny przez `8` i `16` pod późniejszy *mixed-factor folding* w Vitis HLS.
4. **Protokół anty-leakage (`build_datasets`):**
   * **Train + Val:** wyłącznie dzień `2019-03-27`, chronologicznie bez `shuffle` (np. 90%/10% lub `--val-ratio 0.15` dla 85%/15%).
   * **Bufor `purge/embargo = T + H`:** między końcem treningu a początkiem walidacji wycinamy `10 + H` ticków (weryfikowane asercją `train_end + H < val_start - T + 1`), więc żadna przyszła etykieta treningowa nie nachodzi na okno walidacyjne.
   * **Test:** wyłącznie osobny dzień `2020-01-30`, oceniany raz na najlepszym checkpoincie z walidacji.
   * **Normalizacja:** Z-score liczony per spółka **wyłącznie na części treningowej** `2019-03-27` (z clippingiem outlierów `[-10, 10]` pod stabilność INT8).
   * **Próg etykiet (`causal_ema` / `train_mean`):** próg $\alpha = 0.15 \cdot \text{EMA}_{100}(\text{spread}_1)$ zależy tylko od przeszłości i adaptuje się do zmiany spreadu między 2019 a 2020 (alternatywnie stały `mean_spread` z treningu).
5. **Zero-copy okienkowanie (`LOBWindowDataset`):** trzyma jedną ciągłą tablicę cech i wektor indeksów kotwic, dzięki czemu nie duplikuje pamięci 10× (wszystkie 5 spółek mieszczą się w RAM) i gwarantuje, że okna nigdy nie przechodzą przez granice spółek ani dni.
6. **Model bazowy gotowy pod FPGA (`Residual1DCNN`):** dokładna architektura z artykułu S. Liu (2026) (`Conv1 → ResBlock → Conv3 → GAP → FC1 → FC2`, bez Softmaxa), z `FloatFunctional` na gałęzi rezydualnej i metodą `fuse_for_quantization()` (`Conv-BN-ReLU`), trenowana z `FocalLoss` ($\gamma=2.0$) pod wybór najlepszego modelu wg **Macro-F1**.

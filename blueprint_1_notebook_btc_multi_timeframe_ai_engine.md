# Blueprint Pembuatan Single-Notebook: BTC Multi-Timeframe AI Engine (`btc_mtf_research.ipynb`)

Dokumen ini adalah panduan teknis sel demi sel (*cell-by-cell*) untuk membangun, melatih, dan memvalidasi model prediksi probabilistik Bitcoin (`BTCUSDT`) hanya di dalam **1 file Python Notebook** (kompatibel dengan Jupyter Lokal, Google Colab, maupun Kaggle Notebook).

---

## Prinsip Utama Single-Notebook
1. **Zero Training-Serving Skew:** Seluruh rumus indikator wajib dibungkus dalam 1 fungsi murni `build_features(...)` di sel terpisah agar nanti bisa langsung di-*copy-paste* ke backend produksi tanpa perubahan angka.
2. **Zero Data Leakage:** Penggabungan *Multi-Timeframe* (`4H`, `1D` $\rightarrow$ `1H`) wajib menggunakan `close_time` dengan `direction="backward"`, dan validasi wajib memakai **Purged Walk-Forward CV** (jeda embargo 48 jam).
3. **Baseline-First:** Fokus menyelesaikan dan memvalidasi **LightGBM Baseline** terlebih dahulu. Hanya aktifkan sel *Ensemble* (CatBoost + 1D-CNN/BiGRU) jika *Baseline LightGBM* sudah mencetak **Profit Factor $\ge 1.25$** (setelah *fee*).

---

## Struktur Sel Notebook (Cell 1 s.d. Cell 9)

### Cell 1 — Setup Library, Seed & Global Config
* **Install Library (jika di Colab/Kaggle):**
  ```python
  # !pip install -q lightgbm catboost scikit-learn ta shap pyarrow requests matplotlib seaborn
  ```
* **Deterministic Seed:** Set `SEED = 42` untuk `numpy`, `random`, dan `lightgbm`.
* **Single Source of Truth (`CONFIG` dict):**
  ```python
  CONFIG = {
      "symbol": "BTCUSDT",
      "years_back": 5,
      "base_tf": "1h",
      "tp_atr_mult": 2.0,
      "sl_atr_mult": 1.2,
      "tp_clamp": (0.008, 0.045),   # 0.8% - 4.5%
      "sl_clamp": (0.005, 0.025),   # 0.5% - 2.5%
      "horizon_bars": 24,           # 24 jam (vertical barrier)
      "embargo_bars": 48,           # 48 jam jeda anti-leakage antar fold
      "n_walkforward_folds": 8,
      "round_trip_cost": 0.0014,    # 0.10% fee + 0.04% slippage
      "prob_threshold": 0.56,       # Minimum P(win) untuk entry
      "prob_margin": 0.15,          # Minimum |P_long - P_short|
      "data_dir": "./data_cache",
      "artifact_dir": "./artifacts_v1",
  }
  ```

---

### Cell 2 — Data Ingestion & Local Parquet Cache
* **Tugas:** Mengunduh data historis `BTCUSDT` Perpetual Futures (`15m`, `1h`, `4h`, `1d`) dari Binance Futures REST API (`https://fapi.binance.com/fapi/v1/klines`) atau arsip bulanan `data.binance.vision` selama 5 tahun terakhir.
* **Kolom Wajib:** `open_time`, `close_time`, `open`, `high`, `low`, `close`, `volume`, `quote_volume`, `trades_count`, `taker_buy_base_vol`, `taker_buy_quote_vol`.
* **Caching:** Cek dulu apakah file `BTCUSDT_1h.parquet`, `4h`, `1d`, `15m` sudah ada di `CONFIG["data_dir"]`. Jika sudah ada, langsung `pd.read_parquet()` agar tidak mengunduh ulang saat *restart kernel*.
* **Gap Handler:**
  * Konversi `open_time` dan `close_time` ke UTC integer ms / datetime UTC.
  * Reindex `df_1h` per 1 jam penuh. Jika ada *missing bar*, *forward-fill* `close`, set `open = high = low = close`, `volume = 0`, dan tandai `is_gap = 1`.

---

### Cell 3 — Anti-Leakage MTF Alignment (`align_mtf`) + Unit Assertion
* **Fungsi `align_mtf(df_1h, df_4h, df_1d, df_15m)`:**
  1. **Higher Timeframes (`4h`, `1d`):** Hitung indikator dasar per *timeframe* dulu (atau setelahnya), lalu gabungkan ke `df_1h` **wajib** memakai:
     ```python
     df = pd.merge_asof(
         df_1h.sort_values("close_time"),
         df_4h_feat.sort_values("close_time"),
         on="close_time",
         direction="backward",
         suffixes=("", "_4h")
     )
     ```
     Lakukan hal yang sama untuk `df_1d`.
  2. **Lower Timeframe (`15m`):** Kelompokkan tepat 4 bar `15m` yang jatuh di dalam setiap jendela 1 jam (`floor("1h")`) untuk menghasilkan fitur mikrostruktur:
     * `m15_last_ret`: log-return bar 15m ke-4.
     * `m15_vol_backload`: volume bar ke-4 / total volume 4 bar.
     * `m15_taker_accel`: `taker_buy_ratio` bar ke-4 dikurangi bar ke-1.
     * `m15_intra_std`: standar deviasi return 4 bar 15m.
* **Unit Assertion Wajib (Harus Lulus Sebelum Lanjut):**
  * Tulis `assert` yang mengecek sampel baris `df_1h` pada pukul `03:00 UTC` (tutup `03:00`) dan memastikan `close_time_4h` yang menempel adalah `<= 00:00 UTC` (bukan `04:00 UTC`).

---

### Cell 4 — Pure Function Feature Engineering (`build_features`)
* **Aturan Ketat:** Seluruh kode fitur berada di 1 sel murni tanpa menyentuh target/label. **Nol fitur harga absolut** (`close`, `ema_200`, `vwap`, `volume` mentah wajib di-drop dari list `FEATURE_COLS`).
* **7 Kelompok Fitur Stasioner yang Wajib Dihitung:**
  1. **Price Action (`1H`):** Log-return ($k \in \{1, 2, 3, 6, 12, 24, 48, 72\}$), `body_ratio`, `upper_wick_ratio`, `lower_wick_ratio`, `close_pos_in_range`, jarak ke Rolling High/Low (20, 50, 120) dibagi `ATR_14`, `donchian_pos_20`.
  2. **Trend & MA (`1H`, `4H`, `1D`):** $\frac{\text{Close} - \text{EMA}_n}{\text{ATR}}$ ($n \in \{9, 21, 50, 100, 200\}$ di 1H; $21, 50, 200$ di 4H/1D), `ema21_slope_3`, `ema_spread_21_50`, `ema_alignment_score` (`-3..+3`), jarak ke Rolling VWAP 24H & 168H dibagi `ATR`.
  3. **Momentum & Oscillators (`1H`, `4H`, `1D`):**
     * **Stochastic RSI (`14, 14, 3, 3`):** `stoch_rsi_k`, `stoch_rsi_d`, `stoch_rsi_kd_diff`, `stoch_rsi_k_slope_3`, `stoch_oversold_cross`, `stoch_overbought_cross` (plus `4H` dan `1D`).
     * **RSI (`7, 14`):** `rsi_7`, `rsi_14`, `rsi_14_slope_3`, `rsi_14_4h`, `rsi_14_1d`.
     * **RSI Divergence Proxy:** `ZScore(RSI_14, 14) - ZScore(Close, 14)`.
     * **MACD (`12, 26, 9`):** `macd_line / ATR`, `macd_hist / ATR`, `macd_hist_accel` (`1H` & `4H`), plus `CCI(20)`, `Williams %R(14)`.
  4. **Volatility & Regime (`1H`, `4H`, `1D`):** `atr_pct_1h/4h/1d`, `atr_ratio_14_50`, `bb_width`, `bb_pct_b`, `bb_squeeze_pct_rank` (persentil 120 bar), `bb_kc_squeeze` (TTM Squeeze), `adx_1h/4h/1d`, `di_diff_1h`, Garman-Klass Volatility (24 bar).
  5. **Volume & Orderflow (`1H` + `15m`):** `rvol_24`, `rvol_168`, `vol_zscore_48`, `taker_buy_ratio`, `taker_imbalance`, `cvd_norm_6h/24h/72h`, `avg_trade_size_ratio`, `MFI(14)`, `OBV_zscore_24`, plus 4 fitur `m15_*` dari Cell 3.
  6. **Cyclical Time:** `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_ny_session`, `is_london_ny_overlap`, `is_weekend`.
* **Sanitasi Output:** Ganti `inf/-inf` dengan `NaN`, lalu buang baris *warmup* awal (~250 bar pertama).

---

### Cell 5 — Dual-Binary Triple-Barrier Labeling & Sample Weights
* **Fungsi `apply_triple_barrier(df, config)`:**
  * Entry dihitung dari **`Open[t+1]`**.
  * Hitung $\sigma_t = \text{ATR}_{14, 1H}(t) / \text{Close}_t$.
  * Hitung `tp_pct = clip(2.0 * sigma_t, 0.008, 0.045)` dan `sl_pct = clip(1.2 * sigma_t, 0.005, 0.025)`.
  * Loop bar $k = t+1 \dots t+24$ secara kronologis untuk masing-masing arah:
    * **`y_long = 1`** jika `High[k] >= entry * (1 + tp_pct)` tersentuh sebelum `Low[k] <= entry * (1 - sl_pct)` dan sebelum bar ke-24. Jika keduanya kena di bar yang sama, **konservatif anggap SL duluan (`y_long = 0`)**.
    * **`y_short = 1`** jika `Low[k] <= entry * (1 - tp_pct)` tersentuh sebelum `High[k] >= entry * (1 + sl_pct)` dan sebelum bar ke-24. Konflik intra-bar $\rightarrow$ `y_short = 0`.
  * Simpan juga `exit_idx_long` dan `exit_idx_short` untuk menghitung *Sample Uniqueness Weight*.
* **Fungsi `compute_sample_weights(exit_indices)`:**
  * Hitung jumlah label aktif bersamaan $c_t$ di tiap bar, lalu hitung bobot keunikan rata-rata $w_i = \text{mean}(1 / c_t)$ sepanjang durasi label $i$.
* **Buang Baris Gap:** Hapus baris yang jaraknya $\le 24$ jam sebelum `is_gap == 1` agar label tidak rusak.

---

### Cell 6 — Purged Walk-Forward CV & Baseline LightGBM Training
* **Skema Split (`generate_purged_wf_splits`):**
  * Bagi dataset menjadi `8` fold *out-of-sample* berurutan (masing-masing ~3 bulan) dengan *Expanding Window*.
  * Sisipkan **embargo gap 48 bar** di antara akhir *train* dan awal *test* (serta antara *train* dan *val* untuk *early stopping*).
* **Training Loop (Per Fold):**
  1. Jalankan *feature pruning* (hapus fitur dengan korelasi $> 0.95$) **hanya pada *train fold***.
  2. Latih 2 model independen: `lgbm_long` dan `lgbm_short` menggunakan `sample_weight=w_train` dan hyperparameter anti-overfitting (`learning_rate=0.02`, `num_leaves=23`, `max_depth=5`, `min_child_samples=150`, `subsample=0.8`, `colsample_bytree=0.65`, `reg_alpha=2.0`, `reg_lambda=5.0`).
  3. Kumpulkan prediksi *Out-of-Fold* (`oof_prob_long`, `oof_prob_short`).
* **Audit Interpretabilitas:** Plot **Top 20 SHAP Feature Importance** untuk memastikan model belajar dari fitur teknikal yang masuk akal (bukan *noise*).

---

### Cell 7 — (Opsional Fase 2) CatBoost + 1D-CNN/BiGRU + Calibration
* **Gate Wajib:** Hanya jalankan sel ini jika *Baseline LightGBM* di Cell 8 sudah mencetak **Profit Factor $\ge 1.25$**.
* Latih **CatBoost** (`depth=5`, `l2_leaf_reg=8.0`) dan **PyTorch 1D-CNN + BiGRU** (input 64 candle $\times$ 12 kanal stasioner dengan `RobustScaler` di-`fit` per fold).
* Lakukan *Weighted Blending* (`0.45 LGBM + 0.30 CatBoost + 0.25 SeqNet`) dan kalibrasi probabilitas dengan `IsotonicRegression` pada OOF.

---

### Cell 8 — Event-Driven Backtest Simulator & Acceptance Report
* **Simulasi Realistis pada Seluruh Prediksi Out-of-Fold:**
  * Sinyal pada penutupan bar `t`:
    * `LONG` jika `prob_long >= 0.56` dan `(prob_long - prob_short) >= 0.15`.
    * `SHORT` jika `prob_short >= 0.56` dan `(prob_short - prob_long) >= 0.15`.
  * **Max 1 Concurrent Position:** Jika sedang ada posisi terbuka, abaikan sinyal baru hingga posisi keluar (TP, SL, atau Time-Stop 24 jam).
  * **Eksekusi & Biaya:** Masuk di `Open[t+1]`, potong langsung `round_trip_cost = 0.14%` dari *return* tiap transaksi.
* **Cetak Scorecard & Plot:**
  * Metrik wajib: **Total Trades**, **Win Rate**, **Profit Factor (Net)**, **Expectancy (R)**, **Annualized Sharpe Ratio**, **Max Drawdown**, **Brier Score**, dan **% Fold Profitable**.
  * Plot **Equity Curve (OOF)** dibandingkan dengan *Buy & Hold BTC* serta grafik **Drawdown**.
* **Acceptance Gate:** Tampilkan status `PASS` jika `Profit Factor >= 1.35`, `Sharpe >= 1.5`, `Max DD <= 15%`, dan `Fold Consistency >= 70%`.

---

### Cell 9 — Export Artifacts Siap Deploy
Jika hasil Cell 8 berstatus `PASS`, latih ulang model final menggunakan seluruh data hingga bar terbaru (dengan *validation* 10% terakhir + embargo 48 jam untuk *early stopping*) dan simpan ke folder `artifacts_v1/`:
1. `lgbm_long.txt` & `lgbm_short.txt`
2. `feature_manifest.json` (daftar eksak nama & urutan kolom `FEATURE_COLS`)
3. `inference_config.json` (menyimpan `prob_threshold`, `prob_margin`, `tp_atr_mult`, `sl_atr_mult`, `tp_clamp`, `sl_clamp`, `horizon_bars`)

---

## Checklist Verifikasi Sebelum Dianggap Selesai
- [ ] Seluruh notebook dapat dijalankan dari atas ke bawah (`Restart & Run All`) tanpa error.
- [ ] Unit assertion *anti-leakage* di Cell 3 lulus (`assert` `4H` & `1D` `close_time <= 1H close_time`).
- [ ] Tidak ada kolom harga absolut (`open`, `high`, `low`, `close`, `volume`, `ema_*` mentah) di dalam `FEATURE_COLS`.
- [ ] Backtest di Cell 8 menggunakan `Open[t+1]` dan memotong biaya `0.14%` per transaksi.
- [ ] Folder `artifacts_v1/` berhasil terbuat dengan file model + manifest JSON.
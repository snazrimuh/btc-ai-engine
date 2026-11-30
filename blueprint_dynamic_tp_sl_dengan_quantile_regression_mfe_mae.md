# Blueprint Teknis: Dynamic TP & SL via Quantile Regression (MFE & MAE)

Dokumen ini adalah panduan implementasi lengkap untuk meningkatkan `notebook_v2.ipynb` (Combo A1 v2) dari *multiplier* TP/SL statis (`1.3 ATR / 2.0 ATR`) menjadi **Dynamic TP% & SL% berbasis Machine Learning** menggunakan **LightGBM Quantile Regression** terhadap *Maximum Favorable Excursion* (MFE) dan *Maximum Adverse Excursion* (MAE).

---

## 1. Arsitektur Konsep (Two-Stage Prediction)

Sistem memisahkan dua tugas berbeda agar masing-masing model bekerja optimal:

1. **Stage 1 — Direction & Confidence (Model Existing — Tidak Diubah):**
   * Ensemble `75% 5-Seed LGBM + 25% CatBoost` tetap memprediksi probabilitas arah (`P_long`, `P_short`) dan melewati filter *regime* (Mayer200d, DD365d, Halving Cycle, Low-Vol).
2. **Stage 2 — Dynamic Magnitude & Risk (Model Baru — Quantile Regressors):**
   * **Model MFE (TP Predictor):** LightGBM dengan `objective="quantile"` ($\alpha_{\text{tp}} = 0.60$) memprediksi seberapa jauh harga berpotensi bergerak searah dalam $H = 36$ jam ke depan.
   * **Model MAE (SL Predictor):** LightGBM dengan `objective="quantile"` ($\alpha_{\text{sl}} = 0.75$) yang dilatih **khusus pada sampel *winning trades* (`y == 1`)** untuk memprediksi seberapa dalam *drawdown* wajar sebelum harga berbalik mencapai target.
3. **Stage 3 — Dynamic R:R Filter:**
   * Jika rasio $\frac{\text{Predicted TP\%}}{\text{Predicted SL\%}} < \text{min\_rr}$ (default `0.90`), sinyal otomatis di-**SKIP** meskipun probabilitas *classifier*-nya tinggi.

### Mengapa Target Dinormalisasi ke Satuan ATR?
Jangan memprediksi `%` mentah secara langsung karena rentang volatilitas BTC 2018 berbeda dengan 2025. Normalisasi target MFE dan MAE ke dalam **satuan kelipatan ATR ($\sigma_t$)** agar distribusi target 100% stasioner:
$$\text{MFE\_ATR}_t = \frac{\text{MFE\%}_t}{\sigma_t}, \qquad \text{MAE\_ATR}_t = \frac{\text{MAE\%}_t}{\sigma_t}$$
Di mana $\sigma_t = \frac{\text{ATR}_{14, 1H}(t)}{\text{Close}_t}$. Saat *inference*, hasil prediksi dikalikan kembali dengan $\sigma_t$ untuk mendapatkan `TP%` dan `SL%` riil.

---

## 2. Tambahan Konfigurasi (`Cell 1 — CONFIG`)

Tambahkan parameter berikut ke dalam dictionary `CONFIG`:

```python
CONFIG.update({
    # Dynamic TP/SL Quantile Settings
    "use_dynamic_tpsl": True,
    "q_alpha_tp": 0.60,              # Quantile MFE (0.55 - 0.65: makin tinggi = TP makin ambisius)
    "q_alpha_sl": 0.75,              # Quantile MAE pada winning trades (0.70 - 0.80: makin tinggi = SL makin longgar)
    "dyn_tp_clamp": (0.009, 0.060),  # Batas aman TP dinamis: 0.9% - 6.0%
    "dyn_sl_clamp": (0.010, 0.045),  # Batas aman SL dinamis: 1.0% - 4.5%
    "min_dynamic_rr": 0.90,          # Minimal rasio Predicted TP / Predicted SL untuk eksekusi
    "sl_buffer_atr": 0.15,           # Buffer anti stop-hunt (+0.15 ATR di luar prediksi MAE)
    "artifact_dir": "./artifacts_v3_dynamic",
})
```

---

## 3. Target Engineering: MFE & MAE (`Cell 5 — Labeling`)

Tambahkan fungsi `compute_mfe_mae_targets(df, config)` tepat setelah `apply_triple_barrier()` di Cell 5.

* **Formula LONG (horizon $k = t+1 \dots t+H$):**
  $$\text{MFE}_{\text{long}} = \frac{\max(\text{High}_k) - \text{Open}_{t+1}}{\text{Open}_{t+1}}, \qquad \text{MAE}_{\text{long}} = \frac{\text{Open}_{t+1} - \min(\text{Low}_k)}{\text{Open}_{t+1}}$$
* **Formula SHORT (horizon $k = t+1 \dots t+H$):**
  $$\text{MFE}_{\text{short}} = \frac{\text{Open}_{t+1} - \min(\text{Low}_k)}{\text{Open}_{t+1}}, \qquad \text{MAE}_{\text{short}} = \frac{\max(\text{High}_k) - \text{Open}_{t+1}}{\text{Open}_{t+1}}$$

```python
def compute_mfe_mae_targets(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    n = len(df)
    horizon = config["horizon_bars"]

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_14_raw"].values
    sigma = atrs / (closes + 1e-12)

    mfe_long_atr = np.full(n, np.nan)
    mae_long_atr = np.full(n, np.nan)
    mfe_short_atr = np.full(n, np.nan)
    mae_short_atr = np.full(n, np.nan)

    for t in range(n - horizon - 1):
        entry = opens[t + 1]
        sig = max(sigma[t], 1e-6)
        h_slice = highs[t + 1 : t + horizon + 1]
        l_slice = lows[t + 1 : t + horizon + 1]

        max_h = np.max(h_slice)
        min_l = np.min(l_slice)

        # Hitung % excursion (clip minimal 0) lalu konversi ke satuan ATR
        mfe_l = max((max_h - entry) / entry, 0.0) / sig
        mae_l = max((entry - min_l) / entry, 0.0) / sig

        mfe_s = max((entry - min_l) / entry, 0.0) / sig
        mae_s = max((max_h - entry) / entry, 0.0) / sig

        # Clip outlier ekstrem (misal flash crash > 10 ATR) agar regresi stabil
        mfe_long_atr[t] = min(mfe_l, 10.0)
        mae_long_atr[t] = min(mae_l, 10.0)
        mfe_short_atr[t] = min(mfe_s, 10.0)
        mae_short_atr[t] = min(mae_s, 10.0)

    df["sigma_1h"] = sigma
    df["mfe_long_atr"] = mfe_long_atr
    df["mae_long_atr"] = mae_long_atr
    df["mfe_short_atr"] = mfe_short_atr
    df["mae_short_atr"] = mae_short_atr
    return df

# Panggil setelah apply_triple_barrier(df_feat, CONFIG)
df_labeled = compute_mfe_mae_targets(df_labeled, CONFIG)
```

---

## 4. Training Quantile Regressors di Dalam 8-Fold CV (`Cell 6`)

Di dalam loop `for sp in splits:` pada Cell 6, latih 4 model **LightGBM Quantile Regressor** menggunakan `selected_cols` dan `tr_idx` yang sama persis (100% bebas *leakage*).

### Aturan Kritis Training MAE (SL Predictor)
* **MFE (TP):** Dilatih pada seluruh baris `tr_idx` dengan *sample weight* `w_tr_l` / `w_tr_s` agar memahami ekspektasi pergerakan searah secara umum.
* **MAE (SL):** Dilatih **HANYA pada baris `y_long == 1` (untuk Long) atau `y_short == 1` (untuk Short)** di dalam `tr_idx`. Tujuannya agar model mempelajari *drawdown* wajar dari transaksi yang **berhasil menang**, bukan *drawdown* dari transaksi yang gagal.

```python
Q_LGBM_PARAMS = {
    "objective": "quantile",
    "boosting_type": "gbdt",
    "learning_rate": 0.02,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 180,
    "subsample": 0.75,
    "subsample_freq": 1,
    "colsample_bytree": 0.50,
    "reg_alpha": 3.0,
    "reg_lambda": 10.0,
    "n_estimators": 200,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}

# Inisialisasi array OOF sebelum loop splits
oof_tp_long_atr = np.full(len(df_model), np.nan)
oof_sl_long_atr = np.full(len(df_model), np.nan)
oof_tp_short_atr = np.full(len(df_model), np.nan)
oof_sl_short_atr = np.full(len(df_model), np.nan)

# --- DI DALAM LOOP `for sp in splits:` ---
# 1. Quantile MFE (TP) - Long & Short
q_mfe_l = lgb.LGBMRegressor(**Q_LGBM_PARAMS, alpha=CONFIG["q_alpha_tp"])
q_mfe_l.fit(X_tr, df_model.iloc[tr_idx]["mfe_long_atr"].values, sample_weight=w_tr_l)
oof_tp_long_atr[te_idx] = q_mfe_l.predict(X_te)

q_mfe_s = lgb.LGBMRegressor(**Q_LGBM_PARAMS, alpha=CONFIG["q_alpha_tp"])
q_mfe_s.fit(X_tr, df_model.iloc[tr_idx]["mfe_short_atr"].values, sample_weight=w_tr_s)
oof_tp_short_atr[te_idx] = q_mfe_s.predict(X_te)

# 2. Quantile MAE (SL) - Hanya pada winning trades di dalam train fold
win_l_mask = df_model.iloc[tr_idx]["y_long"].values == 1
q_mae_l = lgb.LGBMRegressor(**Q_LGBM_PARAMS, alpha=CONFIG["q_alpha_sl"])
q_mae_l.fit(
    X_tr.iloc[win_l_mask],
    df_model.iloc[tr_idx]["mae_long_atr"].values[win_l_mask],
    sample_weight=w_tr_l[win_l_mask],
)
oof_sl_long_atr[te_idx] = q_mae_l.predict(X_te)

win_s_mask = df_model.iloc[tr_idx]["y_short"].values == 1
q_mae_s = lgb.LGBMRegressor(**Q_LGBM_PARAMS, alpha=CONFIG["q_alpha_sl"])
q_mae_s.fit(
    X_tr.iloc[win_s_mask],
    df_model.iloc[tr_idx]["mae_short_atr"].values[win_s_mask],
    sample_weight=w_tr_s[win_s_mask],
)
oof_sl_short_atr[te_idx] = q_mae_s.predict(X_te)
```

Setelah loop selesai, simpan ke `df_model` dan konversi ke persentase dengan *clamping*:

```python
sig_arr = df_model["sigma_1h"].values
buf = CONFIG["sl_buffer_atr"]
tp_min, tp_max = CONFIG["dyn_tp_clamp"]
sl_min, sl_max = CONFIG["dyn_sl_clamp"]

df_model["dyn_tp_long_pct"]  = np.clip(oof_tp_long_atr * sig_arr, tp_min, tp_max)
df_model["dyn_sl_long_pct"]  = np.clip((oof_sl_long_atr + buf) * sig_arr, sl_min, sl_max)
df_model["dyn_tp_short_pct"] = np.clip(oof_tp_short_atr * sig_arr, tp_min, tp_max)
df_model["dyn_sl_short_pct"] = np.clip((oof_sl_short_atr + buf) * sig_arr, sl_min, sl_max)
```

---

## 5. Integrasi ke Event-Driven Backtest (`Cell 8`)

Perbarui bagian penentuan `tp_p` dan `sl_p` di dalam `run_event_driven_backtest()` agar mengambil angka dinamis sekaligus menerapkan **Dynamic R:R Gate**:

```python
# Ambil array TP/SL dinamis di awal run_event_driven_backtest
dyn_tp_l = oof_df["dyn_tp_long_pct"].values
dyn_sl_l = oof_df["dyn_sl_long_pct"].values
dyn_tp_s = oof_df["dyn_tp_short_pct"].values
dyn_sl_s = oof_df["dyn_sl_short_pct"].values
use_dyn = config.get("use_dynamic_tpsl", False)
min_rr = config.get("min_dynamic_rr", 0.90)

# --- DI DALAM LOOP `while t < n - 2:` setelah signal != 0 ---
if use_dyn:
    tp_p = dyn_tp_l[t] if signal == 1 else dyn_tp_s[t]
    sl_p = dyn_sl_l[t] if signal == 1 else dyn_sl_s[t]
    pred_rr = tp_p / (sl_p + 1e-12)
    # Dynamic R:R Filter: skip jika rasio profit vs risiko tidak layak
    if pred_rr < min_rr:
        t += 1
        continue
else:
    tp_p = tp_pcts[t]
    sl_p = sl_pcts[t]
```

*(Opsional: Simpan juga `"tp_pct": tp_p`, `"sl_pct": sl_p`, dan `"rr": tp_p / sl_p` ke dalam `trades.append(...)` agar Anda bisa mengaudit rata-rata TP%, SL%, dan R:R dinamis yang dihasilkan model).*

---

## 6. Export Artifacts Tambahan (`Cell 9`)

Jika *Acceptance Gate* berstatus `PASS`, latih ulang keempat model Quantile Regressor pada seluruh data `tr_df` dan simpan ke folder `artifacts_v3_dynamic/`:

* `lgbm_q_mfe_long.txt` & `lgbm_q_mfe_short.txt`
* `lgbm_q_mae_long.txt` & `lgbm_q_mae_short.txt`
* Tambahkan kunci `use_dynamic_tpsl`, `q_alpha_tp`, `q_alpha_sl`, `dyn_tp_clamp`, `dyn_sl_clamp`, `min_dynamic_rr`, dan `sl_buffer_atr` ke dalam `inference_config.json`.

---

## 7. Checklist Evaluasi & Tuning untuk Coding Agent

Jalankan pengujian berikut pada 8-Fold Walk-Forward CV yang sama dan bandingkan langsung terhadap baseline **Combo A1 v2** (`Trades: 445`, `WR: 71.91%`, `PF: 1.550`, `Sharpe: 1.907`, `Max DD: 11.73%`, `Net Return: +203.19%`):

* [ ] **Step 1 (Implementasi):** Tambahkan `compute_mfe_mae_targets`, 4 model Quantile LGBM di Cell 6, dan *Dynamic R:R Gate* di Cell 8.
* [ ] **Step 2 (Audit Distribusi):** Cetak statistik deskriptif (`min`, `median`, `mean`, `max`) dari `dyn_tp_pct`, `dyn_sl_pct`, dan `predicted_rr` pada trade yang tereksekusi. Pastikan distribusinya benar-benar dinamis (tidak menumpuk di batas *clamp*).
* [ ] **Step 3 (Grid Audit Ringan — Maks 3 Kombinasi):** Bandingkan 3 kombinasi quantile berikut pada OOF:
  1. **Balanced:** `q_alpha_tp = 0.60`, `q_alpha_sl = 0.75`, `min_dynamic_rr = 0.90`
  2. **High R:R:** `q_alpha_tp = 0.65`, `q_alpha_sl = 0.70`, `min_dynamic_rr = 1.10`
  3. **High WR:** `q_alpha_tp = 0.55`, `q_alpha_sl = 0.80`, `min_dynamic_rr = 0.80`
* [ ] **Step 4 (Keep Gate):** Promosikan ke `artifacts_v3_dynamic/` hanya jika berhasil mempertahankan `% Fold Profitable >= 87.5%` dengan peningkatan pada `Profit Factor` atau `Sharpe Ratio` tanpa memperburuk `Max Drawdown` secara ekstrem.
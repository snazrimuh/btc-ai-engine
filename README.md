# BTC Multi-Timeframe AI Engine

Proyek riset & baseline model probabilistik untuk `BTCUSDT` Perpetual Futures berbasis single-notebook ([notebook.ipynb](./notebook.ipynb)), mengikuti spesifikasi pada [blueprint_1_notebook_btc_multi_timeframe_ai_engine.md](./blueprint_1_notebook_btc_multi_timeframe_ai_engine.md).

## Struktur Proyek

- `notebook.ipynb` — Pipeline lengkap Cell 1–9 (Setup, Data Ingestion & Cache, Anti-Leakage MTF Alignment, Feature Engineering, Triple-Barrier Labeling, Purged Walk-Forward LightGBM, Optional Phase 2 Ensemble, Event-Driven Backtest, dan Export Artifacts).
- `blueprint_1_notebook_btc_multi_timeframe_ai_engine.md` — Panduan arsitektur & kriteria validasi.
- `pyproject.toml` — Definisi dependensi Python (`uv` / `pip`).
- `data_cache/` — Cache lokal data historis Parquet (`15m`, `1h`, `4h`, `1d`).
- `artifacts_v1/` — Model LightGBM & manifest JSON hasil export jika Acceptance Gate `PASS`.

## Menjalankan Secara Lokal

1. Aktifkan virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Jalankan Jupyter Notebook / Lab atau eksekusi via `nbconvert`:
   ```powershell
   jupyter notebook notebook.ipynb
   ```
   Atau langsung dari terminal (non-interaktif):
   ```powershell
   .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
   ```

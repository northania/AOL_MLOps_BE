# Panduan Deployment Backend JakartaAir ke Vercel (Hobby)

Dokumen ini merangkum konfigurasi deployment FastAPI pada **Vercel Hobby** menggunakan Python Runtime & Vercel Functions (Fluid Compute), serta perubahan perilaku untuk pengguna lokal.

## 1. Ringkasan Arsitektur & File Konfigurasi

- **Entrypoint Vercel (`app.py`)**: Mengekspor instance `app` dari `api/main.py` pada root repositori agar terdeteksi otomatis oleh Vercel FastAPI preset tanpa mengandalkan `Dockerfile` atau proses `uvicorn` persisten.
- **Dependensi Minimal (`requirements.txt`)**: Berisi dependensi runtime API saja (sama dengan `requirements-api.txt`) tanpa `dvc`, `mlflow`, `prefect`, maupun `pywin32`.
- **Dependensi Eksperimen (`requirements-experiments.txt`)**: Menyimpan daftar dependensi penuh untuk eksperimen/training MLOps lokal secara terpisah.
- **Versi Python (`.python-version`)**: Menargetkan `3.12` (versi default yang didukung Vercel; pilihan resmi Vercel saat ini: `3.12`, `3.13`, `3.14`).
- **Bundle & Pengecualian (`.vercelignore` dan `vercel.json`)**:
  - Memastikan artefak wajib tetap masuk bundle runtime:
    - `data/dataset/air_quality_historical.csv`
    - `notebooks/models/model.joblib`
    - `notebooks/models/comparison.json`
  - Mengecualikan `.venv/`, `.venv-api/`, `tests/`, `docs/`, `notebooks/wandb/`, `*.ipynb`, serta CSV non-runtime (`air_quality_clean.csv`, `city_info.csv`, `data_dictionary.csv`) agar ukuran bundle tetap seramping mungkin.

## 2. Perubahan Perilaku untuk Pengguna Lokal (`POST /reload`)

- Untuk keamanan deployment publik, endpoint `POST /reload` **dinonaktifkan secara default** (`ENABLE_MODEL_RELOAD=false`) dan akan mengembalikan HTTP `403 Forbidden` dengan pesan penolakan yang jelas.
- **Untuk mengaktifkan kembali `POST /reload` di lingkungan lokal** (misalnya saat terhubung dengan pipeline Prefect lokal):
  - Windows PowerShell:
    ```powershell
    $env:ENABLE_MODEL_RELOAD = "true"
    uvicorn api.main:app --reload --port 8000
    ```
  - Linux/macOS:
    ```bash
    ENABLE_MODEL_RELOAD=true uvicorn api.main:app --reload --port 8000
    ```
- **CORS (`FRONTEND_ORIGINS`)**: Tetap dikonfigurasi melalui environment variable `FRONTEND_ORIGINS` (daftar origin dipisahkan koma, default `http://localhost:5173`).

## 3. Pengaturan Dashboard Vercel (Hobby)

Saat mengimpor repositori `RemiQant/AOL_MLOps_BE` di Vercel Dashboard:

| Pengaturan | Nilai yang Disarankan | Catatan |
|---|---|---|
| **Framework Preset** | `FastAPI` (atau biarkan auto-detect) | Terdeteksi otomatis dari `requirements.txt` + `app.py` |
| **Root Directory** | `.` (biarkan kosong / root repo) | `app.py`, `requirements.txt`, `vercel.json`, `data/`, `notebooks/` berada di root |
| **Build & Output Settings** | Default (override **OFF**) | Vercel menginstal `requirements.txt` dan memaketkan `app.py` secara otomatis |
| **Python Version** | `3.12` | Sudah dikunci via `.python-version` (`3.12`) |

### Environment Variables di Vercel Dashboard

Tambahkan pada **Project Settings -> Environment Variables** (Production & Preview):

1. `FRONTEND_ORIGINS`: URL origin frontend yang diizinkan (pisahkan dengan koma jika lebih dari satu, tanpa spasi berlebih atau trailing slash), misalnya:
   `https://jakartaair-frontend.vercel.app,http://localhost:5173`
2. `ENABLE_MODEL_RELOAD`: `false` (opsional, karena default di kode sudah `false`)

> **Catatan:** Jangan menambahkan kredensial DagsHub/MLflow ke environment Vercel; dataset dan model sudah dibundel langsung di repositori.

## 4. Langkah Verifikasi Setelah Deploy

Ganti `<VERCEL_URL>` dengan URL deployment Anda (misalnya `https://your-backend.vercel.app`):

1. **Health check & ketersediaan model:**
   ```bash
   curl -i https://<VERCEL_URL>/health
   curl -i https://<VERCEL_URL>/models
   ```
   Pastikan status `200 OK`, `status: "ok"`, dan `served: "LightGBM + Optuna"`.

2. **Prediksi & monitoring (verifikasi model asli LightGBM + data historis):**
   ```bash
   curl -i https://<VERCEL_URL>/predict
   curl -i "https://<VERCEL_URL>/predict?date=2026-01-10"
   curl -i "https://<VERCEL_URL>/monitoring?simulate_drift=true"
   ```
   Pastikan prediksi tidak error `500` dan nilai `pm25` valid (> 1).

3. **Proteksi `POST /reload`:**
   ```bash
   curl -i -X POST https://<VERCEL_URL>/reload
   ```
   Pastikan mengembalikan `403 Forbidden` dengan detail `ENABLE_MODEL_RELOAD=false`.

4. **CORS header untuk frontend:**
   ```bash
   curl -i -H "Origin: https://jakartaair-frontend.vercel.app" https://<VERCEL_URL>/health
   ```
   Pastikan header `access-control-allow-origin` sesuai dengan nilai `FRONTEND_ORIGINS`.

## 5. Catatan Risiko & Hal yang Harus Diverifikasi di Vercel Linux Runtime

1. **Dependensi Native LightGBM (`libgomp.so.1`)**:
   - Wheel Linux `lightgbm==4.7.0` (`manylinux_2_27_x86_64.manylinux_2_28_x86_64`) memuat `lib_lightgbm.so` yang me-link ke `libgomp.so.1` dan **tidak** membundel `libgomp` di dalam wheel.
   - Pada container `Dockerfile`, kebutuhan ini dipenuhi lewat `apt-get install libgomp1`. Karena Vercel tidak menjalankan `Dockerfile`, ketersediaan `libgomp.so.1` di runtime Linux serverless Vercel **belum terverifikasi dari lingkungan Windows** dan wajib dicek pada percobaan deploy pertama (periksa Runtime Logs jika terjadi `OSError: libgomp.so.1: cannot open shared object file`).
2. **Ukuran Bundle Serverless (Batas 500 MB standar Python)**:
   - Kombinasi `scipy`, `pandas`, `scikit-learn`, `numpy`, `lightgbm`, `fastapi` berukuran besar (~275+ MB hanya untuk paket utama pada Windows, dan berpotensi mirip atau lebih besar pada wheel Linux).
   - Jika build Vercel melewati batas standar 500 MB uncompressed, periksa apakah proyek sudah menggunakan **Fluid Compute Large Functions** (beta hingga 5 GB, dapat diaktifkan dengan env var `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` sesuai dokumentasi Vercel) atau pertimbangkan hosting container berbasis `Dockerfile` yang sudah tersedia.

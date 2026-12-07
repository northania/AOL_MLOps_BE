# Rancangan Operasi & Prosedur Staging JakartaAir di Azure VM (Docker)

Dokumen ini menjelaskan arsitektur runtime persisten, pemisahan tombol demo dari reload internal, batas penerbitan prakiraan harian, serta prosedur **staging terisolasi** pada Azure VM (port `127.0.0.1:8001`, container `jakartaair-api-staging`, direktori `/opt/jakartaair/staging_runtime`) tanpa menyentuh layanan produksi (`8000` / `jakartaair-api`).

---

## 1. Pemisahan Dataset Bawaan Image & Data Runtime Persisten

* **Dataset bawaan image (`DATA_PATH`)**: `data/dataset/air_quality_historical.csv` dan `notebooks/models/model.joblib` tetap berada di image Docker sebagai fallback.
* **Data runtime persisten (`JAKARTA_RUNTIME_DIR`)**: dipasang via bind mount agar snapshot, status, lock, dan ledger tidak hilang saat container di-restart:
  * **Produksi**: host `/opt/jakartaair/runtime` → container `/data/runtime` (`JAKARTA_RUNTIME_DIR=/data/runtime`)
  * **Staging**: host `/opt/jakartaair/staging_runtime` → container `/data/runtime` (`JAKARTA_RUNTIME_DIR=/data/runtime`)
* **Pemisahan status API vs Disk**: `/health` dan `/monitoring` menampilkan `api_served_data_version` (RAM API), `disk_active_data_version` (`current.json`), dan `api_disk_in_sync` (`true`/`false`), serta `last_reload_status` / `last_reload_error` agar kegagalan reload langsung terlihat.

---

## 2. Pemisahan Tombol Demo (`POST /reload`) & Otomasi (`POST /internal/reload`)

* **Jangan meletakkan `RELOAD_TOKEN` di frontend (`VITE_*`)** — seluruh variabel `VITE_*` ikut terbaca di bundle browser publik.
* **Endpoint terpisah**:
  1. **`POST /internal/reload`**: **wajib** memakai `X-Reload-Token` (atau `Bearer`) yang cocok dengan `RELOAD_TOKEN` di host (`/etc/jakartaair/reload.env`). Selalu menolak `403` jika token tidak diset atau salah. Dipakai khusus oleh `systemd` pada VM.
  2. **`POST /reload` (publik/demo)**: dikontrol lewat `PUBLIC_RELOAD_MODE`:
     * `demo` *(default saat ini)*: mempertahankan fungsi tombol **Reload Model** di website demo tanpa token frontend dan tanpa mengubah perilaku produksi saat ini.
     * `disabled`: menolak `POST /reload` publik dengan `403` (disarankan jika setelah masa demo/presentasi publik tidak boleh memicu reload, sementara `POST /internal/reload` tetap berjalan).
     * `token`: mensyaratkan `RELOAD_TOKEN` (hanya cocok jika nantinya ada proxy BFF server-side).

---

## 3. Batas Penerbitan Prakiraan Harian (`FORECAST_ISSUE_CUTOFF_HOUR_WIB`)

* Input harian penuh sampai `D-1` menghasilkan prediksi target hari berjalan `D`.
* **Aturan kelayakan `operational_live`**:
  * `reference_date == today_wib - 1`, `target_date == today_wib`, dan `issued_at_wib.hour < 06` (`00:00–05:59 WIB`).
  * `bootstrap` hanya membuat snapshot dan **tidak** menerbitkan prakiraan.
  * Prediksi dengan `target_date < today_wib` (mis. `issued_at = 2026-12-08` untuk `target_date = 2026-12-07`) diklasifikasikan sebagai `retrospective`; prediksi pada hari `D` lewat pukul `06:00 WIB` diklasifikasikan sebagai `late_after_cutoff`. Keduanya **tidak** dihitung ke `operational_mean_abs_error` maupun `operational_evaluated_count`.
* **Evaluasi arsip vs ledger live**: `recent_mae` (`archive_recent_mae`) di `/monitoring` adalah evaluasi backtest arsip offline pada `evaluation_pairs = 29` dalam `input_window_days = 30`, sedangkan metrik live terpisah di `operational_forecasts` (bernilai `null` dengan status `"belum tersedia"` jika `operational_evaluated_count == 0`).

---

## 4. Penjadwalan Harian Tunggal di Azure VM (`systemd timer`)

Gunakan **satu** penjadwal di VM (tidak menjalankan scheduler kedua di GitHub Actions):

### `/etc/systemd/system/jakartaair-daily-update.service`
```ini
[Unit]
Description=JakartaAir daily Open-Meteo update and authenticated internal reload
After=docker.service
Requires=docker.service

[Service]
Type=oneshot
WorkingDirectory=/opt/jakartaair/app
EnvironmentFile=/etc/jakartaair/reload.env
ExecStart=/usr/bin/docker exec jakartaair-api python -m src.daily_update update
ExecStart=/usr/bin/curl -fsS -X POST http://127.0.0.1:8000/internal/reload -H "X-Reload-Token: ${RELOAD_TOKEN}"
```

### `/etc/systemd/system/jakartaair-daily-update.timer`
```ini
[Unit]
Description=Run JakartaAir daily update at 00:30 WIB with idempotent retry at 01:15 WIB

[Timer]
OnCalendar=*-*-* 00:30:00 Asia/Jakarta
OnCalendar=*-*-* 01:15:00 Asia/Jakarta
Persistent=true

[Install]
WantedBy=timers.target
```
* Jika `00:30` sudah sukses mempromosikan snapshot & mencatat ledger, `01:15` mendeteksi `no_new_data` tanpa menggandakan snapshot atau menimpa revisi 1.
* Jika `00:30` gagal setelah promosi snapshot tetapi sebelum ledger/reload selesai, `01:15` memulihkan ledger pada jalur `no_new_data` dan memicu `POST /internal/reload` kembali.
* `update.lock` menyimpan PID pemilik; lock hanya dipulihkan bila PID pemilik terbukti sudah mati, dan tidak pernah dihapus selama proses pemilik masih aktif.

### Peran GitHub Actions
* CI menjalankan unit test offline (`python -m unittest discover -s tests -p "test_*.py"`).
* Scheduled smoke check publik memanggil `GET https://<api-domain>/health` dan `GET https://<api-domain>/monitoring` tanpa SSH private key dan tanpa menulis data.

---

## 5. Prosedur Uji Staging Terisolasi di Azure VM (Langkah demi Langkah)

> **Isolasi wajib:** Gunakan [docker-compose.staging.yml](file:///c:/Users/Nathania/Downloads/AOL%20MLOps/AOL_MLOps_BE/docker-compose.staging.yml) dengan container `jakartaair-api-staging`, direktori `/opt/jakartaair/staging_runtime`, dan port `127.0.0.1:8001` agar tidak menyentuh produksi (`8000`, `jakartaair-api`, `/opt/jakartaair/runtime`).

```bash
# 0. Siapkan direktori staging & token sementara di VM
sudo mkdir -p /opt/jakartaair/staging_runtime
export STAGING_RUNTIME_DIR=/opt/jakartaair/staging_runtime
export RELOAD_TOKEN="$(openssl rand -hex 24)"

# 1. Build & jalankan container staging di 127.0.0.1:8001
docker compose -f docker-compose.staging.yml build
docker compose -f docker-compose.staging.yml up -d

# 2. Bootstrap dari CSV kandidat/bawaan (tanpa menerbitkan prakiraan)
docker exec jakartaair-api-staging python -m src.daily_update bootstrap \
  --seed-csv data/dataset/air_quality_historical.csv
docker exec jakartaair-api-staging python -m src.daily_update status

# 3. Uji reload internal terautentikasi dan cek /health & /monitoring
curl -i -X POST http://127.0.0.1:8001/internal/reload
curl -fsS -X POST http://127.0.0.1:8001/internal/reload -H "X-Reload-Token: ${RELOAD_TOKEN}"
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/monitoring

# 4. Uji update idempoten + reload + ledger (jalankan 2x untuk cek idempotensi)
docker exec jakartaair-api-staging python -m src.daily_update update
docker exec jakartaair-api-staging python -m src.daily_update update
curl -fsS -X POST http://127.0.0.1:8001/internal/reload -H "X-Reload-Token: ${RELOAD_TOKEN}"
docker exec jakartaair-api-staging python -m src.daily_update status

# 5. Uji rollback & reload ulang
docker exec jakartaair-api-staging python -m src.daily_update rollback
curl -fsS -X POST http://127.0.0.1:8001/internal/reload -H "X-Reload-Token: ${RELOAD_TOKEN}"
curl -fsS http://127.0.0.1:8001/health

# 6. Bersihkan container staging setelah selesai
docker compose -f docker-compose.staging.yml down
```

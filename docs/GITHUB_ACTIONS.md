# Panduan GitHub Actions CI & Monitoring Produksi (`northania/AOL_MLOps_BE`)

## 1. Ringkasan Workflow

* **[ci.yml](file:///c:/Users/Nathania/Downloads/AOL%20MLOps/AOL_MLOps_BE/.github/workflows/ci.yml)** (`Backend CI`):
  * Trigger: `push` ke `dev` atau `feat/**`, dan `pull_request` menuju `dev` (default branch aktual `northania/AOL_MLOps_BE`).
  * Lingkungan: `ubuntu-latest`, Python `3.11`, memasang `libgomp1` + `requirements-api.txt` + `requirements-dev.txt` (`pytest==9.2.0`, `httpx2==2.18.1` yang disyaratkan `starlette==1.10.0` untuk `TestClient`).
  * Menjalankan seluruh tes offline dengan `JAKARTA_RUNTIME_DIR` sementara (tanpa mengakses produksi, Open-Meteo live, maupun DagsHub).
* **[monitor.yml](file:///c:/Users/Nathania/Downloads/AOL%20MLOps/AOL_MLOps_BE/.github/workflows/monitor.yml)** (`Production Monitor`):
  * Trigger: `workflow_dispatch` dan `schedule` (`23 * * * *`, setiap jam menit ke-23 **UTC** — cron GitHub bisa mengalami keterlambatan antrean runner).
  * Hanya memakai Python 3.11 stdlib ([monitor_production.py](file:///c:/Users/Nathania/Downloads/AOL%20MLOps/AOL_MLOps_BE/scripts/monitor_production.py)) untuk `GET /health`, `GET /predict`, dan `GET /monitoring` (read-only, tanpa `POST /reload` / `/internal/reload` dan tanpa kredensial SSH/Azure).
  * Mengunggah artifact `production_monitor_report.json` (`if: always()`, retensi 14 hari) dan menulis ringkasan ke `GITHUB_STEP_SUMMARY`.

## 2. Mengaktifkan Actions di Fork & Mengatur Variable

1. **Aktifkan Actions di fork `northania/AOL_MLOps_BE`**:
   * Karena repo adalah fork (`fork: true`), buka tab **Actions** di `https://github.com/northania/AOL_MLOps_BE/actions` dan klik **I understand my workflows, go ahead and enable them** bila belum aktif.
   * Pastikan di **Settings → Actions → General**, opsi **Actions permissions** mengizinkan workflow & action resmi (`Allow all actions and reusable workflows` atau kebijakan yang sesuai).
2. **Atur Repository Variable `JAKARTA_API_BASE_URL`**:
   * Buka **Settings → Secrets and variables → Actions → tab Variables → New repository variable**.
   * Name: `JAKARTA_API_BASE_URL`
   * Value: `https://jakartaair-northania.malaysiawest.cloudapp.azure.com`
   * *(Opsional)* Tambahkan variable `MONITOR_TOLERANCE_CUTOFF_HOUR_WIB` (default `2`, artinya `02:00 WIB`).

## 3. Menjalankan Workflow Secara Manual

1. Buka tab **Actions → Production Monitor → Run workflow**.
2. Pilih branch yang berisi workflow (saat sebelum merge ke `dev`, pilih `feat/data-backfill`; setelah merge ke `dev`, pilih `dev`).
3. Klik **Run workflow** dan periksa hasil pada **Summary**, **Annotations** (jika ada `WARNING`/`ERROR`), dan artifact `production-monitor-report`.

## 4. Rencana Membawa ke Default Branch (`dev`) untuk Schedule Otomatis

* Trigger `schedule` (`cron: "23 * * * *"`) di GitHub Actions **hanya berjalan dari default branch** (`dev` pada `northania/AOL_MLOps_BE`).
* Setelah Anda meninjau dan menguji perubahan di `feat/data-backfill`:
  1. Commit dan push branch `feat/data-backfill` ke remote `personal` (`northania/AOL_MLOps_BE`) — **bukan** `origin` (`RemiQant/AOL_MLOps_BE`).
  2. Buka Pull Request di GitHub dari `northania:feat/data-backfill` menuju `northania:dev` (pastikan CI `Backend CI` hijau).
  3. Merge PR tersebut ke `dev` setelah review selesai agar `Production Monitor` terjadwal aktif otomatis setiap jam.

## 5. Template `systemd` VM Azure

Template unit tanpa kredensial untuk VM tersedia di:
* [jakartaair-daily-update.service](file:///c:/Users/Nathania/Downloads/AOL%20MLOps/AOL_MLOps_BE/deploy/systemd/jakartaair-daily-update.service)
* [jakartaair-daily-update.timer](file:///c:/Users/Nathania/Downloads/AOL%20MLOps/AOL_MLOps_BE/deploy/systemd/jakartaair-daily-update.timer)
* [reload.env.example](file:///c:/Users/Nathania/Downloads/AOL%20MLOps/AOL_MLOps_BE/deploy/systemd/reload.env.example)

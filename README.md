# 🍷 Wine Quality (Red & White) — Aplikasi Streamlit

Aplikasi web sederhana: **EDA → Pemodelan → Metrik → Prediksi**, memakai dataset
Wine Quality (UCI, ID 186) gabungan red + white (6.497 baris × 13 kolom, termasuk `wine_type`).

## Struktur
```
wine-app/
├── app.py                         # aplikasi utama
├── data/winequality_combined.csv  # dataset gabungan
├── requirements.txt
├── Dockerfile
└── .streamlit/config.toml
```

## Jalankan lokal
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501

## Deployment 1 — Streamlit Community Cloud (gratis, paling mudah)
1. Buat repo GitHub (publik) dan push seluruh isi folder ini.
2. Buka https://share.streamlit.io lalu login dengan GitHub.
3. Klik **Create app** → pilih repo, branch `main`, dan *Main file path* `app.py`.
4. Klik **Deploy**. Setiap `git push` berikutnya akan memperbarui aplikasi otomatis.

## Deployment 2 — Docker
```bash
docker build -t wine-quality-app .
docker run -p 8501:8501 wine-quality-app
```
Image yang sama dapat dijalankan di Cloud Run, Render, Railway, atau VPS.

## Halaman aplikasi
- **Ringkasan** — jumlah baris/kolom, missing, duplikat, kamus data.
- **EDA** — statistik deskriptif, kualitas data, distribusi, korelasi, outlier (IQR).
- **Pemodelan & Metrik** — Random Forest (klasifikasi/regresi), opsi hapus duplikat,
  class weight, stratified split. Metrik: accuracy, precision, recall, F1, confusion matrix,
  laporan per kelas, MAE/RMSE/R², feature importance.
- **Prediksi** — input nilai fitur dan prediksi quality.

Pengaturan default (klasifikasi, 80:20, 100 pohon, `random_state=42`) menghasilkan
akurasi **66,46%**, sama dengan baseline pada presentasi.

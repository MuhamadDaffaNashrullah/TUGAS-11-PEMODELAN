## TA-11 Stiff ODE Simulator (Robertson Reaction)

Aplikasi web Streamlit untuk tugas TA-11 Metode Numerik yang mendemonstrasikan:

- **Kegagalan metode eksplisit** (Euler, RK4 fixed-step) pada ODE stiff.
- **Keberhasilan dan efisiensi solver stiff implisit** (Radau, BDF, LSODA) serta pembanding RK45.
- Perbandingan **waktu komputasi**, **jumlah evaluasi fungsi (nfev/steps)**, dan **status** solusi.

Aplikasi menggunakan model **reaksi Robertson** sebagai contoh klasik ODE stiff.

---

## 1. Cara Menjalankan Secara Lokal

### Prasyarat

- Python **3.11** terpasang.
- `pip` sudah tersedia.

### Langkah

1. Clone atau download repository ini.
2. Masuk ke direktori project:

   ```bash
   cd path/ke/project
   ```

3. Buat virtual environment (opsional tapi direkomendasikan):

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # di Windows: .venv\Scripts\activate
   ```

4. Install dependensi:

   ```bash
   pip install -r requirements.txt
   ```

5. Jalankan aplikasi Streamlit:

   ```bash
   streamlit run app.py
   ```

6. Buka browser dan akses alamat yang diberikan (biasanya `http://localhost:8501`).

---

## 2. Struktur Project

- `app.py` — kode utama aplikasi Streamlit.
- `requirements.txt` — daftar dependensi Python.
- `Procfile` — perintah start untuk deploy (untuk Railway atau platform serupa).
- `.streamlit/config.toml` — konfigurasi tema Streamlit (opsional tapi disertakan).
- `README.md` — dokumentasi dan panduan.

---

## 3. Cara Deploy ke Railway

### Ringkasan

Railway akan menjalankan aplikasi Streamlit sebagai web service dengan mengikat ke
alamat `0.0.0.0` dan port yang diberikan oleh environment variable `PORT`.

### Langkah Detil

1. **Push repo ke GitHub**

   - Buat repository baru di GitHub.
   - Commit seluruh file project (`app.py`, `requirements.txt`, `Procfile`, dll.).
   - Push ke GitHub.

2. **Buat project baru di Railway**

   - Login ke Railway.
   - Pilih **New Project** → **Deploy from GitHub repo**.
   - Pilih repository GitHub yang berisi project ini.

3. **Konfigurasi service**

   - Railway biasanya akan otomatis membaca `requirements.txt` dan menginstall dependensi.
   - Pastikan environment menggunakan **Python 3.11** (bisa diatur di dashboard jika diperlukan).

4. **Set start command (bila diperlukan)**

   Jika Railway tidak otomatis membaca `Procfile`, set perintah start secara manual pada service:

   ```bash
   streamlit run app.py --server.port $PORT --server.address 0.0.0.0
   ```

   - `--server.port $PORT` memastikan Streamlit menggunakan port yang diberikan Railway.
   - `--server.address 0.0.0.0` memastikan server bind ke semua interface (wajib untuk container).

5. **Environment variable**

   - Railway akan menyediakan `PORT` secara otomatis, jadi Anda **tidak perlu** mengatur `PORT` secara manual.

6. **Healthcheck & masalah umum**

   - Jika container dianggap tidak sehat (healthcheck gagal), pastikan:
     - Perintah start sudah benar (`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`).
     - Tidak ada error impor modul (cek tab Logs di Railway).
     - `requirements.txt` sudah lengkap dan terinstall tanpa error.
   - Jika aplikasi hanya bisa diakses di localhost atau tidak muncul:
     - Pastikan menggunakan `--server.address 0.0.0.0`.
     - Pastikan port **tidak hard-coded** (harus menggunakan `$PORT` dari Railway).

7. **Deploy ulang**

   - Setiap kali Anda push perubahan baru ke GitHub, Railway dapat diatur untuk **auto-deploy**.

---

## 4. Catatan Tambahan

- Aplikasi ini menggunakan:
  - `numpy`, `scipy` untuk pemodelan numerik dan solver ODE.
  - `pandas` untuk tabel kinerja dan ekspor CSV.
  - `matplotlib` untuk pembuatan plot yang ditampilkan di Streamlit.
- UI ditulis dalam bahasa Indonesia dan disesuaikan agar responsif untuk desktop dan mobile.



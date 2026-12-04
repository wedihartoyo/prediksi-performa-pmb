# Aplikasi Prediksi Performa Akademik Murid dari Data PMB

Luaran tesis: model XGBoost dengan penjelasan SHAP untuk memprediksi kategori performa akademik
tahun pertama (rendah / sedang / tinggi) murid SMA Negeri 2, 5, dan 15 Pekanbaru dari data PMB.

## Isi folder

| File / folder | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit (4 halaman) |
| `inti.py` | Praproses, prediksi, dan SHAP (identik dengan notebook Analisis 2) |
| `model/` | `model_xgb.json`, `praproses.json`, `metadata.json` hasil sel 12 notebook Analisis 2 |
| `assets/gambar/` | Gambar hasil penelitian dari notebook Analisis 2 |
| `template_prediksi.csv` | Contoh format unggahan (data contoh, bukan data murid) |
| `requirements.txt` | Daftar pustaka Python |

Folder ini **tidak memuat data murid**. Parameter praproses hanya berisi agregat dari data pelatihan.

## Menjalankan di laptop

```bash
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`.

## Online di Streamlit Community Cloud (gratis)

1. Buat repositori baru di GitHub (boleh *private*), lalu unggah seluruh isi folder ini
   (termasuk folder `model/` dan `assets/`).
2. Masuk ke <https://share.streamlit.io> dengan akun GitHub.
3. Pilih **Create app → Deploy a public app from GitHub**, pilih repositori, branch `main`,
   dan *Main file path* `app.py`.
4. Klik **Deploy**. Setelah beberapa menit aplikasi dapat dibuka lewat tautan `https://....streamlit.app`.

## Memperbarui model

Jika notebook Analisis 2 dijalankan ulang, unduh `paket_streamlit.zip` dari sel 12, lalu ganti isi
folder `model/` dan `assets/gambar/` dengan isi zip tersebut.

## Batasan

Akurasi model sekitar 60%. Hasil prediksi hanya bahan pertimbangan pemetaan kebutuhan pendampingan,
bukan untuk menilai, memberi label, atau menyeleksi murid. Nilai SHAP menjelaskan cara kerja model,
bukan hubungan sebab-akibat.

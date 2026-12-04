# -*- coding: utf-8 -*-
"""
Aplikasi Prediksi Performa Akademik Murid SMA Negeri Pekanbaru
berdasarkan data Penerimaan Murid Baru (PMB) dengan XGBoost dan SHAP.

Jalankan:  streamlit run app.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from inti import ModelPMB, LAINNYA, nama_fitur

DASAR = Path(__file__).parent
GAMBAR = DASAR / "assets" / "gambar"
WARNA = {"Rendah": "#d9534f", "Sedang": "#f0ad4e", "Tinggi": "#5cb85c"}

st.set_page_config(page_title="Prediksi Performa Akademik dari Data PMB", page_icon="🎓", layout="wide")


@st.cache_resource
def muat_model():
    return ModelPMB()


m = muat_model()
KAT = m.kategori_target

st.sidebar.title("🎓 Prediksi Performa Akademik")
st.sidebar.caption("Model XGBoost + SHAP berbasis data PMB\nSMA Negeri 2, 5, dan 15 Pekanbaru")
halaman = st.sidebar.radio("Menu", ["Prediksi satu murid", "Prediksi banyak murid", "Hasil penelitian", "Tentang"])
st.sidebar.divider()
st.sidebar.caption("Hasil prediksi adalah bahan pertimbangan pendampingan, bukan penilaian atau dasar seleksi murid.")


def kartu_probabilitas(prob):
    kol = st.columns(len(KAT))
    for i, k in enumerate(KAT):
        kol[i].metric(f"Peluang {k}", f"{prob[i]:.1%}")


def gambar_waterfall(sv_satu, judul):
    import shap
    sv_satu = sv_satu.__class__(values=sv_satu.values, base_values=sv_satu.base_values, data=sv_satu.data,
                                feature_names=[nama_fitur(f) for f in sv_satu.feature_names])
    plt.figure()
    shap.plots.waterfall(sv_satu, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    plt.title(judul, fontsize=10)
    return fig


# ===========================================================================
if halaman == "Prediksi satu murid":
    st.title("Prediksi satu murid")
    st.write("Isi data PMB seorang murid. Model memperkirakan kategori performa akademik tahun pertama "
             "(rata-rata rapor kelas X semester 1–2) dan menjelaskan faktor yang memengaruhinya.")
    with st.form("form_murid"):
        k1, k2 = st.columns(2)
        rapor = k1.number_input("Rata-rata nilai rapor SMP/MTs", 0.0, 100.0, 88.0, 0.01, format="%.2f")
        usia = k1.number_input("Usia saat penerimaan (tahun)", 12, 21, 15)
        jk = k1.selectbox("Jenis kelamin", m.pilihan("Jenis_Kelamin"))
        jalur = k1.selectbox("Jalur penerimaan", m.pilihan("Jalur_Penerimaan"),
                             index=m.pilihan("Jalur_Penerimaan").index("Zonasi/Domisili"))
        asal = k2.selectbox("Sekolah asal", [LAINNYA] + m.daftar_asal_sekolah())
        ayah = k2.selectbox("Pekerjaan ayah", m.pilihan("Pekerjaan_Ayah"),
                            index=m.pilihan("Pekerjaan_Ayah").index("Wiraswasta"))
        ibu = k2.selectbox("Pekerjaan ibu", m.pilihan("Pekerjaan_Ibu"),
                           index=m.pilihan("Pekerjaan_Ibu").index("Tidak bekerja"))
        kirim = st.form_submit_button("Prediksi", type="primary")
    if kirim:
        mentah = pd.DataFrame([{"Rata_Rapor_SMP": rapor, "Usia": usia, "Jenis_Kelamin": jk, "Jalur_Penerimaan": jalur,
                                "Asal_Sekolah": asal, "Pekerjaan_Ayah": ayah, "Pekerjaan_Ibu": ibu}])
        d, _ = m.seragamkan(mentah)
        F = m.fitur(d)
        prob, pred = m.prediksi(F)
        k = KAT[pred[0]]
        st.markdown(f"### Perkiraan kategori: <span style='color:{WARNA[k]}'>{k}</span>", unsafe_allow_html=True)
        kartu_probabilitas(prob[0])
        if asal == LAINNYA:
            st.info("Sekolah asal tidak ada di data pelatihan, sehingga selisih dari rata-rata sekolah asal dianggap 0.")
        sv = m.shap(F)
        st.subheader("Mengapa model memperkirakan kategori ini?")
        st.caption("Batang merah mendorong ke kategori ini, batang biru menjauhkan. "
                   "Nilai SHAP menjelaskan cara kerja model, bukan hubungan sebab-akibat.")
        st.pyplot(gambar_waterfall(sv[0, :, pred[0]], f"Kontribusi fitur terhadap kategori {k}"), clear_figure=True)
        with st.expander("Lihat penjelasan untuk kategori lain"):
            for i, kk in enumerate(KAT):
                if i != pred[0]:
                    st.pyplot(gambar_waterfall(sv[0, :, i], f"Kontribusi fitur terhadap kategori {kk}"), clear_figure=True)

# ===========================================================================
elif halaman == "Prediksi banyak murid":
    st.title("Prediksi banyak murid")
    st.write("Unggah file CSV atau Excel berisi data PMB. Kolom yang diterima: format data PMB "
             "(`no_5_nilai_rata_rata_rapor`, `no_6_jalur`, `no_9_asal_sekolah`, `no_10_jenis_kelamin`, "
             "`no_11_usia`, `no_13_pekerjaan_ayah`, `no_13_pekerjaan_ibu`) atau format template.")
    tmpl = DASAR / "template_prediksi.csv"
    if tmpl.exists():
        st.download_button("Unduh template CSV", tmpl.read_bytes(), "template_prediksi.csv", "text/csv")
    f = st.file_uploader("File data PMB", type=["csv", "xlsx"])
    if f is not None:
        try:
            if f.name.lower().endswith(".xlsx"):
                raw = pd.read_excel(f)
            else:
                isi = f.getvalue()
                try:
                    teks = isi.decode("utf-8-sig")
                except UnicodeDecodeError:
                    teks = isi.decode("cp1252")
                from io import StringIO
                raw = pd.read_csv(StringIO(teks), sep=None, engine="python")
            d, catatan = m.seragamkan(raw)
        except Exception as e:
            st.error(f"File tidak dapat dibaca: {e}")
            st.stop()
        for c in catatan:
            st.warning(c)
        F = m.fitur(d)
        prob, pred = m.prediksi(F)
        sv = m.shap(F)
        hasil = raw.copy()
        hasil["Prediksi_Kategori"] = [KAT[i] for i in pred]
        for i, k in enumerate(KAT):
            hasil[f"Peluang_{k}"] = prob[:, i].round(3)
        hasil["Faktor_Utama"] = m.alasan_utama(sv, pred)
        st.success(f"{len(hasil)} murid diprediksi.")
        k = st.columns(len(KAT))
        for i, kk in enumerate(KAT):
            k[i].metric(kk, int((pred == i).sum()))
        st.dataframe(hasil, width="stretch", hide_index=True)
        st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False, sep=";").encode("utf-8-sig"),
                           "hasil_prediksi.csv", "text/csv")
        st.caption("Faktor_Utama = tiga fitur dengan nilai SHAP terbesar yang mendorong ke kategori prediksi.")

# ===========================================================================
elif halaman == "Hasil penelitian":
    st.title("Hasil penelitian")
    meta = m.meta
    st.subheader("Kinerja model pada data pengujian")
    kin = pd.DataFrame(meta["kinerja"]).round(3)
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{kin.loc['Accuracy', 'XGBoost']:.3f}",
              f"{kin.loc['Accuracy', 'XGBoost'] - kin.loc['Accuracy'].iloc[1]:+.3f} vs baseline")
    c2.metric("F1-score makro", f"{kin.loc['F1-score makro', 'XGBoost']:.3f}",
              f"{kin.loc['F1-score makro', 'XGBoost'] - kin.loc['F1-score makro'].iloc[1]:+.3f} vs baseline")
    c3.metric("AUC-ROC makro", f"{kin.loc['AUC-ROC makro (OvR)', 'XGBoost']:.3f}",
              f"{kin.loc['AUC-ROC makro (OvR)', 'XGBoost'] - 0.5:+.3f} vs 0,50")
    a, b = st.columns(2)
    a.dataframe(kin, width="stretch")
    b.dataframe(pd.DataFrame(meta["per_kategori"]).T.round(3), width="stretch")
    a, b = st.columns(2)
    for kol, nama in ((a, "05_confusion_matrix.png"), (b, "06_kurva_roc.png")):
        if (GAMBAR / nama).exists():
            kol.image(str(GAMBAR / nama), width="stretch")
    st.subheader("Kinerja menurut jalur penerimaan")
    st.dataframe(pd.DataFrame(meta["kinerja_per_jalur"]).round(3), width="stretch", hide_index=True)
    st.subheader("Kontribusi variabel PMB (SHAP global)")
    shp = pd.DataFrame(meta["shap_per_variabel"]).T
    st.bar_chart(shp["Rata-rata 3 kategori"].sort_values(), horizontal=True)
    pilih = st.selectbox("SHAP summary plot untuk kategori", KAT, index=2)
    p = GAMBAR / f"08_shap_summary_{pilih.lower()}.png"
    if p.exists():
        st.image(str(p), width="stretch")
    with st.expander("Hiperparameter model terbaik"):
        st.json(meta["hiperparameter"])
        st.write(f"Iterasi terbaik (early stopping): {meta['iterasi_terbaik']}")

# ===========================================================================
else:
    st.title("Tentang aplikasi")
    st.markdown("""
Aplikasi ini adalah luaran penelitian tesis **Prediksi Performa Akademik Murid SMA Negeri di Pekanbaru
Berdasarkan Data Penerimaan Murid Baru Menggunakan XGBoost dengan Pendekatan Explainable AI**.

**Data.** Model dilatih dari data PMB dan nilai rapor kelas X murid SMA Negeri 2, 5, dan 15 Pekanbaru
angkatan 2023/2024, 2024/2025, dan 2025/2026 yang sudah dianonimkan. Aplikasi tidak menyimpan data murid.

**Target.** Kategori performa akademik tahun pertama (rendah, sedang, tinggi) berdasarkan tertil
rata-rata rapor kelas X semester 1–2 di dalam tiap sekolah dan angkatan.

**Variabel prediktor.** Rata-rata rapor SMP, jalur penerimaan, asal sekolah, jenis kelamin, usia,
pekerjaan ayah, dan pekerjaan ibu, ditambah fitur turunan selisih rapor dari rata-rata sekolah asal.

**Penjelasan.** Nilai SHAP menunjukkan kontribusi tiap fitur terhadap keputusan model.
SHAP **tidak** membuktikan hubungan sebab-akibat.

**Batasan penggunaan.**
- Akurasi model sekitar 60%, sehingga prediksi dapat keliru, terutama untuk kategori sedang.
- Hasil hanya untuk bahan pertimbangan pemetaan kebutuhan pendampingan, **bukan** untuk menilai,
  memberi label, atau menyeleksi murid.
- Variabel seperti jenis kelamin dan pekerjaan orang tua tidak boleh dijadikan dasar perlakuan berbeda terhadap murid.
- Model hanya berlaku untuk konteks ketiga sekolah dan periode data yang diteliti.
""")

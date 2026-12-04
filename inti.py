# -*- coding: utf-8 -*-
"""Fungsi inti aplikasi: memuat model, praproses data PMB, prediksi, dan penjelasan SHAP.
Praproses identik dengan kelas PraprosesPMB di notebook Analisis 2, tetapi parameternya
dibaca dari model/praproses.json (dihitung dari data pelatihan)."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

DASAR = Path(__file__).parent
NUMERIK = ["Rata_Rapor_SMP", "Usia"]
KATEGORIKAL = ["Jalur_Penerimaan", "Jenis_Kelamin", "Pekerjaan_Ayah", "Pekerjaan_Ibu"]
ASAL = "Asal_Sekolah"
LAINNYA = "(Sekolah lain / tidak ada di daftar)"

PETA_JALUR = {
    "jalur zonasi": "Zonasi/Domisili", "zonasi": "Zonasi/Domisili", "domisili": "Zonasi/Domisili",
    "zonasi/domisili": "Zonasi/Domisili",
    "jalur afirmasi": "Afirmasi", "afirmasi": "Afirmasi", "afirmasi dan disabilitas": "Afirmasi",
    "jalur perpindahan orang tua/wali": "Perpindahan/Mutasi", "mutasi": "Perpindahan/Mutasi",
    "perpindahan/mutasi": "Perpindahan/Mutasi",
    "jalur prestasi": "Prestasi", "prestasi": "Prestasi", "rata-rata nilai rapor": "Prestasi",
    "akademik dan non-akademik": "Prestasi", "tahfizh qur'an": "Prestasi", "kepemimpinan": "Prestasi",
}
SINONIM_PEKERJAAN = {"Wirausaha": "Wiraswasta"}

NAMA_TAMPIL = {
    "Rata_Rapor_SMP": "Rata-rata rapor SMP",
    "Usia": "Usia",
    "Deviasi_Nilai_Sekolah": "Selisih rapor dari rata-rata sekolah asal",
    "Asal_Sekolah_Frek": "Jumlah murid dari sekolah asal yang sama",
}


def nama_fitur(kolom):
    if kolom in NAMA_TAMPIL:
        return NAMA_TAMPIL[kolom]
    if "=" in kolom:
        v, k = kolom.split("=", 1)
        return f"{v.replace('_', ' ')}: {k}"
    return kolom.replace("_", " ")


def rapikan_teks(s):
    return " ".join(str(s).replace("’", "'").split())


def rapikan_asal_sekolah(s):
    s = rapikan_teks(s).upper()
    s = re.sub(r"\bSMPN\b\.?\s*", "SMP NEGERI ", s)
    s = re.sub(r"\bSMP N\b\s*", "SMP NEGERI ", s)
    s = re.sub(r"\bMTS\.?\s*N(EGERI)?\b\s*", "MTSN ", s)
    s = re.sub(r"\bPEKAN BARU\b", "PEKANBARU", s)
    return " ".join(s.split())


def ke_angka(seri):
    if pd.api.types.is_numeric_dtype(seri):
        return seri
    return pd.to_numeric(seri.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")


class ModelPMB:
    def __init__(self, folder=DASAR / "model"):
        self.p = json.load(open(folder / "praproses.json", encoding="utf-8"))
        self.meta = json.load(open(folder / "metadata.json", encoding="utf-8"))
        self.kategori_target = self.meta["kategori_target"]
        self.model = xgb.XGBClassifier()
        self.model.load_model(str(folder / "model_xgb.json"))
        self._explainer = None

    # ---- pilihan untuk formulir ----
    def pilihan(self, var):
        return self.p["kategori"][var]

    def daftar_asal_sekolah(self):
        return sorted(self.p["frek_asal"])

    # ---- penyeragaman data mentah (format PMB atau template) ----
    def seragamkan(self, df):
        d = df.copy()
        d.columns = [str(c).strip() for c in d.columns]
        alias = {"no_5_nilai_rata_rata_rapor": "Rata_Rapor_SMP", "no_6_jalur": "Jalur_Penerimaan",
                 "no_9_asal_sekolah": "Asal_Sekolah", "no_10_jenis_kelamin": "Jenis_Kelamin",
                 "no_11_usia": "Usia", "no_13_pekerjaan_ayah": "Pekerjaan_Ayah", "no_13_pekerjaan_ibu": "Pekerjaan_Ibu"}
        d = d.rename(columns={k: v for k, v in alias.items() if k in d.columns})
        kurang = [c for c in NUMERIK + KATEGORIKAL + [ASAL] if c not in d.columns]
        if kurang:
            raise ValueError(f"Kolom tidak ditemukan: {', '.join(kurang)}")
        catatan = []
        for c in NUMERIK:
            d[c] = ke_angka(d[c])
        jalur = d["Jalur_Penerimaan"].map(lambda s: PETA_JALUR.get(rapikan_teks(s).lower(), rapikan_teks(s)))
        tak = sorted(set(jalur) - set(self.pilihan("Jalur_Penerimaan")) - {"nan"})
        if tak:
            catatan.append(f"Jalur tidak dikenal dianggap kosong (diisi modus): {tak}")
        d["Jalur_Penerimaan"] = jalur.where(jalur.isin(self.pilihan("Jalur_Penerimaan")))
        d["Jenis_Kelamin"] = d["Jenis_Kelamin"].map(
            lambda s: {"L": "Laki-laki", "P": "Perempuan"}.get(rapikan_teks(s).upper(), rapikan_teks(s)))
        d["Jenis_Kelamin"] = d["Jenis_Kelamin"].where(d["Jenis_Kelamin"].isin(self.pilihan("Jenis_Kelamin")))
        for c in ["Pekerjaan_Ayah", "Pekerjaan_Ibu"]:
            p = d[c].map(rapikan_teks).replace(SINONIM_PEKERJAAN)
            d[c] = p.where(p.isin(self.pilihan(c)) | p.isin(["nan", ""]), "Lain-lain").replace({"nan": np.nan, "": np.nan})
        d[ASAL] = d[ASAL].map(lambda s: np.nan if pd.isna(s) or s == LAINNYA else rapikan_asal_sekolah(s))
        nilai_salah = ~d["Rata_Rapor_SMP"].between(0, 100) & d["Rata_Rapor_SMP"].notna()
        if nilai_salah.any():
            catatan.append(f"{int(nilai_salah.sum())} baris rata-rata rapor di luar 0–100 dianggap kosong")
            d.loc[nilai_salah, "Rata_Rapor_SMP"] = np.nan
        return d, catatan

    # ---- praproses (identik dengan PraprosesPMB.transform) ----
    def fitur(self, d):
        p = self.p
        X = d.copy()
        for c in NUMERIK:
            X[c] = X[c].fillna(p["median"][c])
            if c not in p["tanpa_capping"]:
                X[c] = X[c].clip(p["bawah"][c], p["atas"][c])
        for c in KATEGORIKAL:
            X[c] = X[c].fillna(p["modus"][c])
        out = pd.DataFrame(index=X.index)
        out["Rata_Rapor_SMP"] = X["Rata_Rapor_SMP"]
        out["Usia"] = X["Usia"]
        rerata = X[ASAL].map(p["rerata_asal"]).astype(float).fillna(X["Rata_Rapor_SMP"])
        out["Deviasi_Nilai_Sekolah"] = (X["Rata_Rapor_SMP"] - rerata).clip(*p["dev_batas"])
        out["Asal_Sekolah_Frek"] = X[ASAL].map(p["frek_asal"]).astype(float).fillna(0)
        for c in KATEGORIKAL:
            for k in p["kategori"][c]:
                out[f"{c}={k}"] = (X[c] == k).astype(int)
        out = out.reindex(columns=p["kolom"], fill_value=0)
        return out.drop(columns=[c for c in p["buang"] if c in out.columns])

    def prediksi(self, F):
        prob = self.model.predict_proba(F)
        return prob, prob.argmax(axis=1)

    @property
    def explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def shap(self, F):
        return self.explainer(F)

    def alasan_utama(self, sv, pred, n=3):
        """Fitur dengan nilai SHAP positif terbesar ke arah kategori yang diprediksi."""
        kolom = list(sv.feature_names)
        hasil = []
        for i, c in enumerate(pred):
            v = pd.Series(sv.values[i, :, c], index=kolom)
            atas = v[v > 0].sort_values(ascending=False).head(n)
            hasil.append("; ".join(nama_fitur(k) for k in atas.index))
        return hasil

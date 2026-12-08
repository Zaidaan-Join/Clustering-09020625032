import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Segmentasi Pelanggan Grosir", page_icon="🛒", layout="wide")

FILE_MODEL = "model_segmentasi.json"
FILE_HASIL = "hasil_segmentasi_pelanggan_grosir.csv"
LABEL_CHANNEL = {1: "Horeca", 2: "Retail"}
LABEL_REGION = {1: "Lisbon", 2: "Oporto", 3: "Lainnya"}

if not Path(FILE_MODEL).exists() or not Path(FILE_HASIL).exists():
    st.error(f"File {FILE_MODEL} dan {FILE_HASIL} harus berada di folder yang sama dengan app.py.")
    st.stop()


@st.cache_data
def muat_model():
    with open(FILE_MODEL, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def muat_hasil():
    return pd.read_csv(FILE_HASIL)


model = muat_model()
kolom = model["kolom"]
mean = np.array(model["mean"])
scale = np.array(model["scale"])
pusat = np.array(model["pusat"])
id_cluster = model["id_cluster"]
nama = model["nama_cluster"]          # kunci berupa teks: "0", "1", ...
rata_semua = model["rata_semua"]


def tentukan_segmen(nilai):
    """Langkah yang sama dengan notebook: log1p -> scaling -> centroid terdekat."""
    x = np.log1p(np.array([float(nilai[k]) for k in kolom]))
    z = (x - mean) / scale
    jarak = np.linalg.norm(pusat - z, axis=1)
    return id_cluster[int(np.argmin(jarak))], jarak


st.title("🛒 Segmentasi Pelanggan Grosir")
st.caption(f"Model terbaik: {model['model']} | Metodologi CRISP-DM | Dataset Wholesale Customers")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Prediksi Segmen", "Hasil Segmentasi", "Perbandingan Algoritma", "Tentang Proyek"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    st.subheader("Tentukan segmen pelanggan baru")
    st.write("Masukkan pengeluaran tahunan pelanggan pada enam kategori produk. "
             "Nilai awal adalah rata-rata seluruh pelanggan.")

    with st.form("form_prediksi"):
        kol = st.columns(3)
        nilai = {}
        for i, k in enumerate(kolom):
            nilai[k] = kol[i % 3].number_input(k, min_value=0, value=int(rata_semua[k]), step=100)
        kirim = st.form_submit_button("Tentukan segmen", type="primary")

    if kirim:
        c, jarak = tentukan_segmen(nilai)
        key = str(c)
        st.success(f"Pelanggan ini masuk **Cluster {c}**: {nama[key]}")

        m1, m2 = st.columns(2)
        m1.metric("Jumlah pelanggan di segmen ini", model["jumlah"][key])
        m2.metric("Persen dari seluruh pelanggan",
                  f"{model['jumlah'][key] / sum(model['jumlah'].values()) * 100:.1f}%")

        st.markdown("**Rekomendasi tindakan:** " + model["rekomendasi"][key])

        perb = pd.DataFrame({
            "Pelanggan ini": nilai,
            f"Rata-rata Cluster {c}": model["profil_rata"][key],
            "Rata-rata seluruh pelanggan": rata_semua}).reindex(kolom)
        st.markdown("**Perbandingan pengeluaran (satuan asli)**")
        st.bar_chart(perb, stack=False)
        st.dataframe(perb.round(0), use_container_width=True)

        tabel_jarak = pd.DataFrame({
            "Cluster": id_cluster,
            "Ciri utama": [nama[str(i)] for i in id_cluster],
            "Jarak ke pusat cluster": np.round(jarak, 3)}).sort_values("Jarak ke pusat cluster")
        st.markdown("**Jarak ke tiap cluster** (makin kecil makin dekat)")
        st.dataframe(tabel_jarak, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Hasil segmentasi 440 pelanggan")
    hasil = muat_hasil().copy()
    hasil["Channel"] = hasil["Channel"].map(LABEL_CHANNEL)
    hasil["Region"] = hasil["Region"].map(LABEL_REGION)

    f1, f2 = st.columns(2)
    pilih_segmen = f1.multiselect("Segmen", sorted(hasil["Segmen"].unique()),
                                  default=sorted(hasil["Segmen"].unique()))
    pilih_channel = f2.multiselect("Channel", sorted(hasil["Channel"].dropna().unique()),
                                   default=sorted(hasil["Channel"].dropna().unique()))
    tampil = hasil[hasil["Segmen"].isin(pilih_segmen) & hasil["Channel"].isin(pilih_channel)]

    st.metric("Pelanggan ditampilkan", f"{len(tampil)} dari {len(hasil)}")

    if len(tampil):
        st.markdown("**Jumlah pelanggan per segmen**")
        st.bar_chart(tampil["Segmen"].value_counts())

        profil = tampil.groupby("Segmen")[kolom].mean().round(0)
        profil.insert(0, "Jumlah", tampil["Segmen"].value_counts())
        st.markdown("**Rata-rata pengeluaran per segmen (satuan asli)**")
        st.dataframe(profil, use_container_width=True)

        st.markdown("**Data pelanggan**")
        st.dataframe(tampil, hide_index=True, use_container_width=True)
        st.download_button("Unduh data yang ditampilkan (CSV)",
                           tampil.to_csv(index=False).encode("utf-8"),
                           file_name="segmentasi_terfilter.csv", mime="text/csv")
    else:
        st.info("Tidak ada pelanggan yang cocok dengan filter.")

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Perbandingan tiga algoritma")
    pb = pd.DataFrame(model["perbandingan"]).set_index("Algoritma")
    st.dataframe(pb.round(3), use_container_width=True)
    st.markdown(f"Algoritma yang dipilih untuk aplikasi ini: **{model['model']}**.")

    g1, g2 = st.columns(2)
    g1.markdown("**Silhouette** (makin tinggi makin baik)")
    g1.bar_chart(pb["Silhouette"])
    g2.markdown("**Noise (%)** (makin rendah makin baik)")
    g2.bar_chart(pb["Noise (%)"])

    st.caption("Silhouette dan DBI pada DBSCAN dihitung tanpa noise sehingga tidak sebanding langsung "
               "dengan dua algoritma lain. Model dinyatakan layak segmentasi jika noise tidak lebih dari 10% "
               "dan cluster terkecil minimal 5% dari seluruh pelanggan.")

# ---------------------------------------------------------------- Tab 4
with tab4:
    st.subheader("Tentang proyek")
    st.markdown("""
**Tujuan.** Mengelompokkan pelanggan grosir berdasarkan pola pengeluaran tahunan pada enam kategori
produk (Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen), lalu membandingkan tiga algoritma
clustering: K-Means (baseline), Hierarchical Clustering (Ward), dan DBSCAN.

**Alur CRISP-DM.** Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation,
dan Deployment (aplikasi ini).

**Cara aplikasi menentukan segmen.** Pengeluaran yang dimasukkan diubah dengan log1p, distandarkan
dengan rata-rata dan simpangan baku data latih, lalu dibandingkan jaraknya ke pusat (centroid) tiap
cluster. Cluster dengan jarak terdekat menjadi segmen pelanggan tersebut.

**Keterbatasan.**
- Skor Silhouette tergolong rendah, artinya cluster saling beririsan. Baca segmen sebagai kecenderungan,
  bukan batas tegas.
- Data hanya berisi pengeluaran tahunan tanpa dimensi waktu, sehingga tren tidak terlihat.
- Jumlah cluster (k) dipilih dengan mempertimbangkan makna bisnis, bukan hanya skor tertinggi.
- Nama segmen dibuat otomatis dari kategori yang pengeluarannya jauh di atas rata-rata.
""")

"""
Dashboard Streamlit - Prediksi Risiko Putus Studi Mahasiswa (XGBoost)
Jalankan lokal : streamlit run app.py
File pendukung : preprocessing.py, model/xgb_dropout.joblib, dataset.csv (opsional)
"""
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from preprocessing import add_features

MODEL_PATH = "model/xgb_dropout.joblib"
DATA_PATH = "dataset.csv"
DERIVED = ["Sem1 approval rate", "Sem2 approval rate", "Total approved",
           "Total enrolled", "Average grade", "Grade change", "Approved change"]

st.set_page_config(page_title="Prediksi Risiko Putus Studi", page_icon="🎓", layout="wide")


# ----------------------------------------------------------------------------
# Muat artefak
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    return df


if not os.path.exists(MODEL_PATH):
    st.error(f"File model tidak ditemukan: `{MODEL_PATH}`. Jalankan notebook sampai sel penyimpanan model terlebih dahulu.")
    st.stop()

A = load_artifacts()
model, scaler = A["model"], A["scaler"]
FEATURES, NUM_COLS, CLASSES, D = A["features"], A["num_cols"], A["class_names"], A["defaults"]
IDX_DROP = CLASSES.index("Dropout")
LABEL_ID = {"Dropout": "Putus studi", "Enrolled": "Masih terdaftar", "Graduate": "Lulus"}
COLORS = {"Dropout": "#e74c3c", "Enrolled": "#f39c12", "Graduate": "#27ae60"}


def predict(user_inputs: dict):
    """Susun 1 baris fitur -> fitur turunan -> normalisasi -> probabilitas kelas."""
    base = [f for f in FEATURES if f not in DERIVED]
    row = {c: user_inputs.get(c, D[c]) for c in base}      # fitur lain = median data latih
    X = add_features(pd.DataFrame([row]))[FEATURES]
    Xs = X.copy()
    Xs[NUM_COLS] = scaler.transform(X[NUM_COLS])
    return model.predict_proba(Xs)[0]


def risk_level(p: float):
    if p < 0.33:
        return "RENDAH", "green"
    if p < 0.66:
        return "SEDANG", "orange"
    return "TINGGI", "red"


# ----------------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------------
st.title("🎓 Prediksi Risiko Putus Studi Mahasiswa")
st.caption("Model XGBoost berdasarkan faktor akademik dan sosial ekonomi · 3 kelas: Dropout, Enrolled, Graduate")

tab_pred, tab_model, tab_data = st.tabs(["🔮 Prediksi", "📊 Tentang Model", "🗂️ Data"])

# ============================ TAB PREDIKSI ===================================
with tab_pred:
    with st.sidebar:
        st.header("Input Data Mahasiswa")
        st.subheader("Profil & Sosial Ekonomi")
        age = st.slider("Usia saat mendaftar", 17, 70, int(D["Age at enrollment"]))
        gender = st.radio("Jenis kelamin", ["Perempuan", "Laki-laki"], horizontal=True)
        scholarship = st.checkbox("Penerima beasiswa")
        debtor = st.checkbox("Memiliki tunggakan (debtor)")
        tuition = st.checkbox("SPP lunas tepat waktu", value=True)
        displaced = st.checkbox("Mahasiswa perantau (displaced)")
        course = st.selectbox("Kode program studi", A["course_codes"])
        adm = st.slider("Nilai masuk (0-200)", 0.0, 200.0, float(D["Admission grade"]))
        prev = st.slider("Nilai kualifikasi sebelumnya (0-200)", 0.0, 200.0, float(D["Previous qualification (grade)"]))

        st.subheader("Kinerja Akademik")
        st.markdown("**Semester 1**")
        c1, c2 = st.columns(2)
        enr1 = c1.number_input("MK diambil", 0, 30, 6, key="e1")
        apr1 = c2.number_input("MK lulus", 0, 30, 5, key="a1")
        grd1 = st.slider("Rata-rata nilai sem 1 (0-20)", 0.0, 20.0, 12.0)
        st.markdown("**Semester 2**")
        c3, c4 = st.columns(2)
        enr2 = c3.number_input("MK diambil", 0, 30, 6, key="e2")
        apr2 = c4.number_input("MK lulus", 0, 30, 5, key="a2")
        grd2 = st.slider("Rata-rata nilai sem 2 (0-20)", 0.0, 20.0, 12.0)

        go = st.button("Prediksi", type="primary", width="stretch")

    if apr1 > enr1 or apr2 > enr2:
        st.warning("Jumlah MK lulus tidak boleh melebihi jumlah MK yang diambil. Periksa kembali input di sidebar.")

    inputs = {
        "Age at enrollment": age, "Gender": int(gender == "Laki-laki"),
        "Scholarship holder": int(scholarship), "Debtor": int(debtor),
        "Tuition fees up to date": int(tuition), "Displaced": int(displaced),
        "Course": course, "Admission grade": adm, "Previous qualification (grade)": prev,
        "Curricular units 1st sem (enrolled)": enr1, "Curricular units 1st sem (approved)": apr1,
        "Curricular units 1st sem (grade)": grd1,
        "Curricular units 2nd sem (enrolled)": enr2, "Curricular units 2nd sem (approved)": apr2,
        "Curricular units 2nd sem (grade)": grd2,
    }

    if go:
        proba = predict(inputs)
        pred = CLASSES[int(np.argmax(proba))]
        risk = float(proba[IDX_DROP])
        level, color = risk_level(risk)

        m1, m2, m3 = st.columns(3)
        m1.metric("Prediksi status", f"{pred} ({LABEL_ID[pred]})")
        m2.metric("Skor risiko putus studi", f"{risk * 100:.1f}%")
        m3.markdown(f"#### Tingkat risiko: :{color}[{level}]")
        st.progress(min(max(risk, 0.0), 1.0))

        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.bar(CLASSES, proba * 100, color=[COLORS[c] for c in CLASSES])
        ax.set_ylabel("Probabilitas (%)")
        ax.set_ylim(0, 105)
        ax.bar_label(bars, fmt="%.1f")
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)

        if level == "TINGGI":
            st.error("Risiko tinggi: prioritaskan bimbingan akademik, konseling, dan tinjauan bantuan finansial.")
        elif level == "SEDANG":
            st.warning("Risiko sedang: pantau capaian semester berikutnya dan tawarkan pendampingan akademik.")
        else:
            st.success("Risiko rendah: tetap pantau capaian akademik secara berkala.")
        st.caption("Fitur yang tidak ada di sidebar memakai nilai median data latih. Hasil ini adalah prediksi statistik, bukan keputusan akhir.")
    else:
        st.info("Isi data mahasiswa di sidebar kiri, lalu klik **Prediksi**.")

# ============================ TAB MODEL ======================================
with tab_model:
    st.subheader("Fitur Paling Berpengaruh (importance gain)")
    imp = pd.Series(A["importance"]).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values, color="#2980b9")
    ax.set_xlabel("Importance (gain)")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    st.markdown(
        "- **Algoritma:** XGBoost (`multi:softprob`) dengan bobot kelas seimbang\n"
        "- **Normalisasi:** StandardScaler pada 25 fitur numerik kontinu\n"
        "- **Skor risiko:** probabilitas kelas *Dropout* (rendah < 33%, sedang 33–66%, tinggi > 66%)"
    )

# ============================ TAB DATA =======================================
with tab_data:
    data = load_dataset()
    if data is None:
        st.info("File `dataset.csv` tidak ditemukan, tab ini dilewati.")
    else:
        st.subheader("Distribusi Status Mahasiswa pada Dataset")
        counts = data["Target"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.bar(counts.index, counts.values, color=[COLORS.get(c, "#7f8c8d") for c in counts.index])
        ax.bar_label(bars)
        ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig)
        st.caption(f"{len(data):,} mahasiswa · {data.shape[1] - 1} fitur")
        st.dataframe(data.head(50), width="stretch")

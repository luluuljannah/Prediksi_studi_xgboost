"""
Dashboard Streamlit - Prediksi Risiko Putus Studi Mahasiswa (XGBoost)
Jalankan lokal : python -m streamlit run app.py
File pendukung : preprocessing.py, xgb_dropout.joblib (folder utama ATAU model/), dataset.csv
Opsional       : metrics.json (hasil evaluasi dari notebook), assets/*.png (gambar evaluasi)
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Circle

from preprocessing import add_features

st.set_page_config(page_title="Prediksi Risiko Putus Studi", page_icon="🎓", layout="wide")

MODEL_CANDIDATES = ["model/xgb_dropout.joblib", "xgb_dropout.joblib"]
DATA_PATH = "dataset.csv"
DERIVED = ["Sem1 approval rate", "Sem2 approval rate", "Total approved",
           "Total enrolled", "Average grade", "Grade change", "Approved change"]

# ----------------------------------------------------------------------------
# Hasil evaluasi dari notebook (default = hasil run notebook Anda).
# Jika ada metrics.json di folder yang sama, isinya menggantikan nilai di bawah.
# ----------------------------------------------------------------------------
METRICS = {
    "n_test": 885,
    "roc_auc": 0.8882,
    "best_params": {"n_estimators": 600, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8,
                    "colsample_bytree": 0.8, "min_child_weight": 1, "gamma": 1, "reg_alpha": 0.1, "reg_lambda": 2},
    "compare": [
        {"Model": "Decision Tree",     "CV F1-macro (mean)": 0.6804, "Akurasi": 0.6667, "Precision (macro)": 0.6591, "Recall (macro)": 0.6541, "F1 (macro)": 0.6381, "ROC-AUC (OvR)": 0.8298},
        {"Model": "Random Forest",     "CV F1-macro (mean)": 0.7234, "Akurasi": 0.7537, "Precision (macro)": 0.7073, "Recall (macro)": 0.7053, "F1 (macro)": 0.7046, "ROC-AUC (OvR)": 0.8859},
        {"Model": "XGBoost (default)", "CV F1-macro (mean)": 0.7062, "Akurasi": 0.7571, "Precision (macro)": 0.7080, "Recall (macro)": 0.7048, "F1 (macro)": 0.7059, "ROC-AUC (OvR)": 0.8806},
        {"Model": "XGBoost (tuned)",   "CV F1-macro (mean)": 0.7391, "Akurasi": 0.7446, "Precision (macro)": 0.7119, "Recall (macro)": 0.7202, "F1 (macro)": 0.7079, "ROC-AUC (OvR)": 0.8882},
    ],
    "report": {
        "Dropout":  {"precision": 0.8167, "recall": 0.6901, "f1-score": 0.7481, "support": 284},
        "Enrolled": {"precision": 0.4585, "recall": 0.6604, "f1-score": 0.5412, "support": 159},
        "Graduate": {"precision": 0.8606, "recall": 0.8100, "f1-score": 0.8345, "support": 442},
        "accuracy": 0.7446,
        "macro avg": {"precision": 0.7119, "recall": 0.7202, "f1-score": 0.7079},
    },
    "risk_tab": {"Dropout": {"Rendah": 64, "Sedang": 40, "Tinggi": 180},
                 "Enrolled": {"Rendah": 116, "Sedang": 26, "Tinggi": 17},
                 "Graduate": {"Rendah": 420, "Sedang": 18, "Tinggi": 4}},
}
if os.path.exists("metrics.json"):
    try:
        with open("metrics.json", encoding="utf-8") as f:
            METRICS.update(json.load(f))
    except Exception:
        pass

COURSE = {33: "Biofuel Production Technologies", 171: "Animation & Multimedia Design", 8014: "Social Service (malam)",
          9003: "Agronomy", 9070: "Communication Design", 9085: "Veterinary Nursing", 9119: "Informatics Engineering",
          9130: "Equinculture", 9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
          9556: "Oral Hygiene", 9670: "Advertising & Marketing Mgmt", 9773: "Journalism & Communication",
          9853: "Basic Education", 9991: "Management (malam)"}

NAMA_FITUR = {
    "Sem2 approval rate": "Tingkat kelulusan MK sem 2", "Sem1 approval rate": "Tingkat kelulusan MK sem 1",
    "Curricular units 2nd sem (approved)": "Jumlah MK lulus sem 2", "Curricular units 1st sem (approved)": "Jumlah MK lulus sem 1",
    "Curricular units 2nd sem (grade)": "Nilai rata-rata sem 2", "Curricular units 1st sem (grade)": "Nilai rata-rata sem 1",
    "Curricular units 2nd sem (enrolled)": "Jumlah MK diambil sem 2", "Curricular units 1st sem (enrolled)": "Jumlah MK diambil sem 1",
    "Curricular units 2nd sem (evaluations)": "Jumlah evaluasi sem 2", "Curricular units 1st sem (evaluations)": "Jumlah evaluasi sem 1",
    "Tuition fees up to date": "SPP lunas tepat waktu", "Scholarship holder": "Penerima beasiswa", "Debtor": "Memiliki tunggakan",
    "Total approved": "Total MK lulus", "Total enrolled": "Total MK diambil", "Average grade": "Rata-rata nilai",
    "Grade change": "Perubahan nilai sem 1→2", "Approved change": "Perubahan MK lulus sem 1→2",
    "Admission grade": "Nilai masuk", "Age at enrollment": "Usia saat mendaftar", "Course": "Program studi",
    "Gender": "Jenis kelamin", "Previous qualification (grade)": "Nilai kualifikasi sebelumnya", "Application mode": "Jalur pendaftaran",
}
LABEL_ID = {"Dropout": "Putus studi", "Enrolled": "Masih terdaftar", "Graduate": "Lulus"}
WARNA = {"Dropout": "#ef4444", "Enrolled": "#f59e0b", "Graduate": "#10b981"}
IKON = {"Dropout": "⚠️", "Enrolled": "📘", "Graduate": "🎓"}

# ----------------------------------------------------------------------------
# Gaya (CSS) - netral terhadap mode terang/gelap
# ----------------------------------------------------------------------------
st.markdown("""
<style>
.block-container {padding-top: 1.3rem; max-width: 1280px;}
.hero {background: linear-gradient(120deg,#312e81 0%,#6d28d9 52%,#be185d 100%);
       border-radius: 24px; padding: 30px 36px; color:#fff; margin-bottom:16px;
       box-shadow: 0 14px 34px rgba(79,70,229,.30); position:relative; overflow:hidden;}
.hero:after {content:"🎓"; position:absolute; right:30px; top:6px; font-size:7rem; opacity:.14;}
.hero h1 {color:#fff; margin:0; font-size:2.1rem; line-height:1.2; padding:0;}
.hero p {margin:8px 0 14px; opacity:.93; font-size:1.02rem; max-width:760px;}
.chip {display:inline-block; background:rgba(255,255,255,.17); border:1px solid rgba(255,255,255,.32);
       border-radius:999px; padding:4px 13px; margin:0 8px 4px 0; font-size:.8rem; font-weight:600;}
.kpi {border:1px solid rgba(128,128,128,.28); border-radius:16px; padding:14px 18px; background:rgba(128,128,128,.07);
      border-top:4px solid var(--c,#6366f1);}
.kpi .v {font-size:1.7rem; font-weight:800; line-height:1.1;}
.kpi .t {font-size:.72rem; opacity:.7; text-transform:uppercase; letter-spacing:.08em; font-weight:700;}
.kpi .s {font-size:.78rem; opacity:.6;}
.card {border:1px solid rgba(128,128,128,.28); border-radius:18px; padding:20px 22px; background:rgba(128,128,128,.07); height:100%;}
.lbl {font-size:.74rem; opacity:.7; text-transform:uppercase; letter-spacing:.08em; font-weight:700;}
.big {font-size:2.1rem; font-weight:800; line-height:1.15; margin-top:4px;}
.pill {display:inline-block; padding:7px 18px; border-radius:999px; font-weight:800; color:#fff; letter-spacing:.04em; margin-top:6px;}
.prow {display:flex; justify-content:space-between; font-size:.92rem; margin:12px 0 5px; font-weight:600;}
.pbar {height:12px; border-radius:999px; background:rgba(128,128,128,.22); overflow:hidden;}
.pfill {height:100%; border-radius:999px;}
.ins {padding:11px 15px; border-radius:12px; margin-bottom:9px; border-left:5px solid; font-size:.93rem;}
.ins.bad  {background:rgba(239,68,68,.12);  border-color:#ef4444;}
.ins.warn {background:rgba(245,158,11,.14); border-color:#f59e0b;}
.ins.good {background:rgba(16,185,129,.12); border-color:#10b981;}
.prof {display:inline-block; border:1px solid rgba(128,128,128,.3); border-radius:999px; padding:4px 12px; margin:0 6px 6px 0;
       font-size:.82rem; background:rgba(128,128,128,.08);}
.sim {border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:14px 16px; background:rgba(128,128,128,.07); height:100%;}
.sim .d {font-size:1.5rem; font-weight:800;}
.step {border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:14px 16px; background:rgba(128,128,128,.07); height:100%;}
.stack {display:flex; height:22px; border-radius:8px; overflow:hidden; margin:6px 0 2px;}
.stack div {height:100%; color:#fff; font-size:.72rem; font-weight:700; text-align:center; line-height:22px;}
.footer {text-align:center; opacity:.6; font-size:.8rem; margin-top:34px;}
button[data-baseweb="tab"] {font-weight:700;}
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({"text.color": "#888", "axes.labelcolor": "#888",
                     "xtick.color": "#888", "ytick.color": "#888", "axes.edgecolor": "#888"})


# ----------------------------------------------------------------------------
# Muat model & data
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts(path):
    return joblib.load(path)


@st.cache_data
def load_dataset():
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    return df


model_path = next((p for p in MODEL_CANDIDATES if os.path.exists(p)), None)
if model_path is None:
    st.error("File model `xgb_dropout.joblib` tidak ditemukan. Letakkan di folder utama atau di folder `model/`.")
    st.stop()

A = load_artifacts(model_path)
model, scaler = A["model"], A["scaler"]
FEATURES, NUM_COLS, CLASSES, D = A["features"], A["num_cols"], A["class_names"], A["defaults"]
IDX_DROP = CLASSES.index("Dropout")


def predict(inp: dict):
    base = [f for f in FEATURES if f not in DERIVED]
    row = {c: inp.get(c, D[c]) for c in base}            # fitur lain = median data latih
    X = add_features(pd.DataFrame([row]))[FEATURES]
    Xs = X.copy()
    Xs[NUM_COLS] = scaler.transform(X[NUM_COLS])
    return model.predict_proba(Xs)[0]


def level_of(p):
    if p < 0.33:
        return "RENDAH", "#10b981"
    if p < 0.66:
        return "SEDANG", "#f59e0b"
    return "TINGGI", "#ef4444"


def gauge(risk):
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.set_aspect("equal"); ax.axis("off")
    for lo, hi, col in [(0, .33, "#10b981"), (.33, .66, "#f59e0b"), (.66, 1, "#ef4444")]:
        ax.add_patch(Wedge((0, 0), 1, 180 - hi * 180, 180 - lo * 180, width=0.3, color=col, alpha=.92))
    ang = np.deg2rad(180 - risk * 180)
    ax.plot([0, 0.74 * np.cos(ang)], [0, 0.74 * np.sin(ang)], color="#555", lw=3.2, solid_capstyle="round")
    ax.add_patch(Circle((0, 0), 0.07, color="#555"))
    _, col = level_of(risk)
    ax.text(0, -0.30, f"{risk * 100:.1f}%", ha="center", va="center", fontsize=26, fontweight="bold", color=col)
    ax.text(-1.0, -0.08, "0%", ha="center", fontsize=9); ax.text(1.0, -0.08, "100%", ha="center", fontsize=9)
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-0.55, 1.1)
    fig.patch.set_alpha(0); ax.patch.set_alpha(0)
    return fig


def bar_html(cls, p):
    return (f'<div class="prow"><span>{IKON[cls]} {cls} <span style="opacity:.6;font-weight:500">({LABEL_ID[cls]})</span></span>'
            f'<span>{p * 100:.1f}%</span></div>'
            f'<div class="pbar"><div class="pfill" style="width:{p * 100:.1f}%;background:{WARNA[cls]}"></div></div>')


def insights(i):
    out = []
    out.append(("bad", "💸 Memiliki tunggakan biaya, sinyal risiko sosial ekonomi.") if i["Debtor"] else ("good", "✅ Tidak memiliki tunggakan."))
    out.append(("good", "✅ SPP lunas tepat waktu.") if i["Tuition fees up to date"] else ("bad", "💳 SPP belum lunas tepat waktu, faktor yang kuat pada model."))
    if i["Scholarship holder"]:
        out.append(("good", "🎖️ Penerima beasiswa."))
    for s, e, a in [(1, i["Curricular units 1st sem (enrolled)"], i["Curricular units 1st sem (approved)"]),
                    (2, i["Curricular units 2nd sem (enrolled)"], i["Curricular units 2nd sem (approved)"])]:
        if e == 0:
            out.append(("warn", f"📭 Tidak mengambil mata kuliah di semester {s}."))
        else:
            r = a / e
            if r < 0.5:
                out.append(("bad", f"📉 Hanya {r:.0%} mata kuliah lulus di semester {s}."))
            elif r < 0.8:
                out.append(("warn", f"📊 {r:.0%} mata kuliah lulus di semester {s}, masih bisa ditingkatkan."))
            else:
                out.append(("good", f"📈 {r:.0%} mata kuliah lulus di semester {s}."))
    for s, e, g in [(1, i["Curricular units 1st sem (enrolled)"], i["Curricular units 1st sem (grade)"]),
                    (2, i["Curricular units 2nd sem (enrolled)"], i["Curricular units 2nd sem (grade)"])]:
        if e > 0 and g < 10:
            out.append(("bad", f"📝 Rata-rata nilai semester {s} ({g:.1f}) di bawah 10."))
    return out


def simulasi(i, base_risk):
    """Hitung ulang risiko jika satu faktor diubah (what-if)."""
    skenario = []
    if i["Debtor"]:
        skenario.append(("💸 Tunggakan dilunasi", {**i, "Debtor": 0}))
    if not i["Tuition fees up to date"]:
        skenario.append(("💳 SPP lunas tepat waktu", {**i, "Tuition fees up to date": 1}))
    if not i["Scholarship holder"]:
        skenario.append(("🎖️ Mendapat beasiswa", {**i, "Scholarship holder": 1}))
    e2, a2 = i["Curricular units 2nd sem (enrolled)"], i["Curricular units 2nd sem (approved)"]
    if e2 > 0 and a2 < e2:
        skenario.append(("📈 Semua MK sem 2 lulus", {**i, "Curricular units 2nd sem (approved)": e2}))
    return [(lab, float(predict(j)[IDX_DROP]) - base_risk, float(predict(j)[IDX_DROP])) for lab, j in skenario]


# ----------------------------------------------------------------------------
# State awal & skenario cepat
# ----------------------------------------------------------------------------
DEFAULT = {"age": int(D["Age at enrollment"]), "gender": "Perempuan", "sch": False, "debt": False,
           "tui": True, "disp": False, "course": A["course_codes"][0],
           "adm": float(D["Admission grade"]), "prev": float(D["Previous qualification (grade)"]),
           "e1": 6, "a1": 5, "g1": 12.0, "e2": 6, "a2": 5, "g2": 12.0}
for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)

PRESETS = {
    "✏️ Isi manual": None,
    "🔴 Contoh risiko tinggi": {**DEFAULT, "age": 27, "gender": "Laki-laki", "debt": True, "tui": False, "sch": False,
                               "adm": 110.0, "prev": 110.0, "e1": 6, "a1": 1, "g1": 6.0, "e2": 6, "a2": 0, "g2": 0.0},
    "🟡 Contoh risiko sedang": {**DEFAULT, "age": 23, "debt": False, "tui": True, "sch": False,
                               "adm": 125.0, "prev": 125.0, "e1": 6, "a1": 3, "g1": 11.0, "e2": 6, "a2": 2, "g2": 8.0},
    "🟢 Contoh risiko rendah": {**DEFAULT, "age": 19, "sch": True, "debt": False, "tui": True,
                               "adm": 150.0, "prev": 150.0, "e1": 6, "a1": 6, "g1": 14.0, "e2": 6, "a2": 6, "g2": 15.0},
}


def apply_preset():
    p = PRESETS.get(st.session_state["preset"])
    if p:
        st.session_state.update(p)


# ----------------------------------------------------------------------------
# Header + KPI performa model
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>Prediksi Risiko Putus Studi Mahasiswa</h1>
  <p>Sistem peringatan dini berbasis XGBoost yang membaca faktor akademik dan sosial ekonomi untuk
     menandai mahasiswa yang perlu pendampingan lebih awal.</p>
  <span class="chip">🤖 XGBoost</span><span class="chip">📚 Faktor akademik</span>
  <span class="chip">💰 Faktor sosial ekonomi</span><span class="chip">🎯 Dropout · Enrolled · Graduate</span>
</div>
""", unsafe_allow_html=True)

rep = METRICS["report"]
kpis = [("Akurasi", f"{rep['accuracy'] * 100:.1f}%", f"pada {METRICS['n_test']} data uji", "#6366f1"),
        ("F1-score (macro)", f"{rep['macro avg']['f1-score'] * 100:.1f}%", "rata-rata 3 kelas", "#8b5cf6"),
        ("ROC-AUC (OvR)", f"{METRICS['roc_auc']:.3f}", "kemampuan memisahkan kelas", "#ec4899"),
        ("Recall Dropout", f"{rep['Dropout']['recall'] * 100:.1f}%", "mahasiswa dropout terdeteksi", "#ef4444")]
for col, (t, v, s, c) in zip(st.columns(4), kpis):
    col.markdown(f'<div class="kpi" style="--c:{c}"><div class="t">{t}</div><div class="v">{v}</div><div class="s">{s}</div></div>',
                 unsafe_allow_html=True)
st.markdown("")

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("🧾 Data Mahasiswa")
    st.selectbox("Skenario cepat", list(PRESETS), key="preset", on_change=apply_preset)

    st.subheader("👤 Profil & Sosial Ekonomi")
    st.slider("Usia saat mendaftar", 17, 70, key="age")
    st.radio("Jenis kelamin", ["Perempuan", "Laki-laki"], horizontal=True, key="gender")
    st.checkbox("Penerima beasiswa", key="sch")
    st.checkbox("Memiliki tunggakan (debtor)", key="debt")
    st.checkbox("SPP lunas tepat waktu", key="tui")
    st.checkbox("Mahasiswa perantau (displaced)", key="disp")
    st.selectbox("Program studi", A["course_codes"], key="course",
                 format_func=lambda c: f"{c} · {COURSE.get(c, 'Program studi')}")
    st.slider("Nilai masuk (0-200)", 0.0, 200.0, key="adm")
    st.slider("Nilai kualifikasi sebelumnya (0-200)", 0.0, 200.0, key="prev")

    st.subheader("📚 Kinerja Akademik")
    st.markdown("**Semester 1**")
    c1, c2 = st.columns(2)
    c1.number_input("MK diambil", 0, 30, key="e1")
    c2.number_input("MK lulus", 0, 30, key="a1")
    st.slider("Rata-rata nilai sem 1 (0-20)", 0.0, 20.0, key="g1")
    st.markdown("**Semester 2**")
    c3, c4 = st.columns(2)
    c3.number_input("MK diambil", 0, 30, key="e2")
    c4.number_input("MK lulus", 0, 30, key="a2")
    st.slider("Rata-rata nilai sem 2 (0-20)", 0.0, 20.0, key="g2")

S = st.session_state
inputs = {
    "Age at enrollment": S.age, "Gender": int(S.gender == "Laki-laki"),
    "Scholarship holder": int(S.sch), "Debtor": int(S.debt),
    "Tuition fees up to date": int(S.tui), "Displaced": int(S.disp),
    "Course": S.course, "Admission grade": S.adm, "Previous qualification (grade)": S.prev,
    "Curricular units 1st sem (enrolled)": S.e1, "Curricular units 1st sem (approved)": S.a1,
    "Curricular units 1st sem (grade)": S.g1,
    "Curricular units 2nd sem (enrolled)": S.e2, "Curricular units 2nd sem (approved)": S.a2,
    "Curricular units 2nd sem (grade)": S.g2,
}

tab_pred, tab_model, tab_data, tab_info = st.tabs(["🔮 Prediksi", "📊 Performa Model", "🗂️ Eksplorasi Data", "ℹ️ Panduan"])

# ============================ TAB PREDIKSI ===================================
with tab_pred:
    if S.a1 > S.e1 or S.a2 > S.e2:
        st.warning("Jumlah MK lulus tidak boleh melebihi jumlah MK yang diambil. Periksa kembali input di sidebar.")

    proba = predict(inputs)
    pred = CLASSES[int(np.argmax(proba))]
    risk = float(proba[IDX_DROP])
    level, lcolor = level_of(risk)

    chips = [f"👤 {S.age} tahun · {S.gender}", f"📖 {COURSE.get(S.course, S.course)}",
             "🎖️ Beasiswa" if S.sch else "🎖️ Tanpa beasiswa", "💸 Ada tunggakan" if S.debt else "💸 Tanpa tunggakan",
             f"📚 Sem 1: {S.a1}/{S.e1} lulus", f"📚 Sem 2: {S.a2}/{S.e2} lulus"]
    st.markdown("".join(f'<span class="prof">{c}</span>' for c in chips), unsafe_allow_html=True)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown('<div class="card"><div class="lbl">Skor risiko putus studi</div>', unsafe_allow_html=True)
        st.pyplot(gauge(risk), clear_figure=True)
        st.markdown(f'<div style="text-align:center"><span class="pill" style="background:{lcolor}">RISIKO {level}</span></div></div>',
                    unsafe_allow_html=True)
    with right:
        bars = "".join(bar_html(c, proba[i]) for i, c in enumerate(CLASSES))
        st.markdown(f"""
        <div class="card">
          <div class="lbl">Prediksi status</div>
          <div class="big" style="color:{WARNA[pred]}">{IKON[pred]} {pred}
            <span style="font-size:1rem;opacity:.65;font-weight:600">· {LABEL_ID[pred]}</span></div>
          <div style="margin-top:14px" class="lbl">Probabilitas tiap kelas</div>
          {bars}
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    col_a, col_b = st.columns([1.15, 1], gap="large")
    with col_a:
        st.subheader("🔍 Indikator dari data yang diisi")
        urut = {"bad": 0, "warn": 1, "good": 2}
        for kind, text in sorted(insights(inputs), key=lambda x: urut[x[0]]):
            st.markdown(f'<div class="ins {kind}">{text}</div>', unsafe_allow_html=True)
        st.caption("Indikator berbasis aturan sederhana dari input, bukan penjelasan internal model.")
    with col_b:
        st.subheader("🧭 Saran tindak lanjut")
        if level == "TINGGI":
            st.error("**Prioritas tinggi.** Jadwalkan konseling akademik, tinjau kemungkinan bantuan biaya, dan pantau capaian mata kuliah secara berkala.")
        elif level == "SEDANG":
            st.warning("**Perlu dipantau.** Tawarkan pendampingan akademik dan evaluasi ulang setelah semester berikutnya.")
        else:
            st.success("**Kondisi baik.** Lanjutkan pemantauan rutin dan dorong mahasiswa mempertahankan capaiannya.")
        st.caption("Fitur yang tidak ada di sidebar memakai nilai median data latih. Hasil ini prediksi statistik, bukan keputusan akhir.")

    sims = simulasi(inputs, risk)
    if sims:
        st.subheader("🧪 Simulasi: bagaimana jika…")
        for col, (lab, delta, new) in zip(st.columns(len(sims)), sims):
            warna = "#10b981" if delta < -0.005 else "#ef4444" if delta > 0.005 else "#888"
            arah = "▼" if delta < -0.005 else "▲" if delta > 0.005 else "•"
            col.markdown(f'<div class="sim"><div class="lbl">{lab}</div>'
                         f'<div class="d" style="color:{warna}">{arah} {abs(delta) * 100:.1f} poin</div>'
                         f'<div style="opacity:.7;font-size:.85rem">risiko menjadi {new * 100:.1f}%</div></div>',
                         unsafe_allow_html=True)
        st.caption("Simulasi memakai model prediktif dengan mengubah satu faktor; ini bukan bukti bahwa mengubah faktor tersebut menyebabkan penurunan risiko.")

# ============================ TAB PERFORMA MODEL =============================
with tab_model:
    st.subheader("Perbandingan Model pada Data Uji")
    cmp_df = pd.DataFrame(METRICS["compare"]).set_index("Model")
    cols_show = [c for c in ["CV F1-macro (mean)", "Akurasi", "Precision (macro)", "Recall (macro)", "F1 (macro)", "ROC-AUC (OvR)"] if c in cmp_df]
    tbl = cmp_df[cols_show]
    st.dataframe(tbl.style.format("{:.4f}").highlight_max(axis=0, color="rgba(99,102,241,.35)"), width="stretch")
    st.caption("Sel yang ditandai = nilai terbaik pada metrik tersebut. Data uji: 20% dari dataset (stratified).")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    metrik = [m for m in ["Akurasi", "F1 (macro)", "ROC-AUC (OvR)"] if m in tbl]
    x = np.arange(len(tbl)); w = 0.26
    for k, (m, c) in enumerate(zip(metrik, ["#6366f1", "#ec4899", "#10b981"])):
        bars = ax.bar(x + (k - 1) * w, tbl[m].values, w, label=m, color=c)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, color="#888")
    ax.set_xticks(x); ax.set_xticklabels(tbl.index, fontsize=9)
    ax.set_ylim(0.5, 1.0); ax.legend(fontsize=8, ncol=3, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.patch.set_alpha(0); ax.patch.set_alpha(0)
    st.pyplot(fig, clear_figure=True)

    st.subheader("Kinerja per Kelas (XGBoost tuned)")
    for col, cls in zip(st.columns(3), ["Dropout", "Enrolled", "Graduate"]):
        r = rep[cls]
        col.markdown(f"""<div class="card" style="border-top:4px solid {WARNA[cls]}">
            <div class="lbl">{IKON[cls]} {cls}</div>
            <div class="prow"><span>Precision</span><span>{r['precision']:.3f}</span></div>
            <div class="prow" style="margin-top:2px"><span>Recall</span><span>{r['recall']:.3f}</span></div>
            <div class="prow" style="margin-top:2px"><span>F1-score</span><span>{r['f1-score']:.3f}</span></div>
            <div class="prow" style="margin-top:2px"><span>Support</span><span>{int(r['support'])}</span></div>
        </div>""", unsafe_allow_html=True)
    st.caption("Kelas *Enrolled* paling sulit diprediksi (precision rendah) karena statusnya berada di antara Dropout dan Graduate.")

    st.subheader("Seberapa Bisa Dipercaya Level Risiko?")
    rt = METRICS["risk_tab"]
    for lvl, colr in [("Rendah", "#10b981"), ("Sedang", "#f59e0b"), ("Tinggi", "#ef4444")]:
        d = {c: rt[c][lvl] for c in ["Dropout", "Enrolled", "Graduate"]}
        tot = sum(d.values()) or 1
        seg = "".join(f'<div style="width:{v / tot * 100:.1f}%;background:{WARNA[c]}">{v / tot * 100:.0f}%</div>'
                      for c, v in d.items() if v / tot > 0.04)
        st.markdown(f'<div class="prow"><span><b style="color:{colr}">Level {lvl}</b> · {tot} mahasiswa</span>'
                    f'<span style="opacity:.7">{d["Dropout"] / tot * 100:.1f}% benar-benar dropout</span></div>'
                    f'<div class="stack">{seg}</div>', unsafe_allow_html=True)
    st.caption("Merah = Dropout, kuning = Enrolled, hijau = Graduate (status aktual pada data uji). "
               "Semakin tinggi level risiko, semakin besar porsi mahasiswa yang benar-benar dropout.")

    st.subheader("Fitur Paling Berpengaruh")
    imp = pd.Series(A["importance"]).sort_values().tail(12)
    imp.index = [NAMA_FITUR.get(k, k) for k in imp.index]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(imp.index, imp.values, color=plt.cm.cool(np.linspace(0.25, 0.95, len(imp))))
    ax.set_xlabel("Importance (gain)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.patch.set_alpha(0); ax.patch.set_alpha(0)
    st.pyplot(fig, clear_figure=True)

    bp = METRICS.get("best_params")
    if bp:
        with st.expander("⚙️ Hiperparameter terbaik hasil RandomizedSearchCV"):
            st.json(bp)

    galeri = [("assets/06_confusion_matrix.png", "Confusion matrix"), ("assets/07_roc_curve.png", "Kurva ROC One-vs-Rest"),
              ("assets/05_kurva_pelatihan.png", "Kurva pelatihan"), ("assets/08_perbandingan_model.png", "Perbandingan model")]
    ada = [(p, t) for p, t in galeri if os.path.exists(p)]
    if ada:
        with st.expander("🖼️ Gambar evaluasi dari notebook"):
            for (p, t), col in zip(ada, st.columns(2) * 2):
                col.image(p, caption=t)

# ============================ TAB DATA =======================================
with tab_data:
    data = load_dataset()
    if data is None:
        st.info("File `dataset.csv` tidak ditemukan, tab ini dilewati.")
    else:
        m1, m2, m3 = st.columns(3)
        n = len(data); nd = int((data["Target"] == "Dropout").sum())
        m1.metric("Jumlah mahasiswa", f"{n:,}")
        m2.metric("Jumlah fitur", data.shape[1] - 1)
        m3.metric("Persentase dropout", f"{nd / n * 100:.1f}%")

        g1, g2 = st.columns([1, 1.6], gap="large")
        with g1:
            st.subheader("Distribusi status")
            cnt = data["Target"].value_counts()
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.pie(cnt.values, labels=cnt.index, colors=[WARNA.get(c, "#999") for c in cnt.index],
                   autopct="%1.1f%%", startangle=90, wedgeprops=dict(width=0.42, edgecolor="none"),
                   textprops=dict(color="#888", fontsize=9))
            fig.patch.set_alpha(0)
            st.pyplot(fig, clear_figure=True)
        with g2:
            st.subheader("Persentase dropout per kelompok")
            spec = [("Debtor", "Tunggakan", {0: "Tidak", 1: "Ya"}),
                    ("Tuition fees up to date", "SPP", {0: "Belum lunas", 1: "Lunas"}),
                    ("Scholarship holder", "Beasiswa", {0: "Tidak", 1: "Ya"})]
            fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.6), sharey=True)
            for ax, (col, ttl, mp) in zip(axes, spec):
                rate = data.groupby(col)["Target"].apply(lambda s: (s == "Dropout").mean() * 100)
                bars = ax.bar([mp[k] for k in rate.index], rate.values, color=["#6366f1", "#ef4444"][: len(rate)], width=.6)
                ax.bar_label(bars, fmt="%.0f%%", color="#888", fontsize=9)
                ax.set_title(ttl, fontsize=10, color="#888")
                ax.spines[["top", "right"]].set_visible(False)
                ax.patch.set_alpha(0)
            axes[0].set_ylabel("% dropout"); axes[0].set_ylim(0, 100)
            fig.patch.set_alpha(0); plt.tight_layout()
            st.pyplot(fig, clear_figure=True)

        with st.expander("Lihat 50 baris pertama dataset"):
            st.dataframe(data.head(50), width="stretch")

# ============================ TAB PANDUAN ====================================
with tab_info:
    st.subheader("Cara Menggunakan")
    s1, s2, s3 = st.columns(3)
    s1.markdown('<div class="step"><b>1️⃣ Isi data</b><br><span style="opacity:.75">Gunakan sidebar kiri, atau pilih <i>Skenario cepat</i> untuk contoh siap pakai.</span></div>', unsafe_allow_html=True)
    s2.markdown('<div class="step"><b>2️⃣ Baca hasil</b><br><span style="opacity:.75">Lihat skor risiko, probabilitas tiap kelas, dan indikator yang mempengaruhi.</span></div>', unsafe_allow_html=True)
    s3.markdown('<div class="step"><b>3️⃣ Coba simulasi</b><br><span style="opacity:.75">Lihat perkiraan perubahan risiko jika satu faktor, misalnya SPP, diperbaiki.</span></div>', unsafe_allow_html=True)

    st.subheader("Cara Membaca Skor Risiko")
    k1, k2, k3 = st.columns(3)
    k1.markdown('<div class="step"><b style="color:#10b981">🟢 Rendah</b> · skor &lt; 33%<br><span style="opacity:.75">Peluang putus studi kecil.</span></div>', unsafe_allow_html=True)
    k2.markdown('<div class="step"><b style="color:#f59e0b">🟡 Sedang</b> · skor 33–66%<br><span style="opacity:.75">Perlu dipantau.</span></div>', unsafe_allow_html=True)
    k3.markdown('<div class="step"><b style="color:#ef4444">🔴 Tinggi</b> · skor &gt; 66%<br><span style="opacity:.75">Prioritas intervensi.</span></div>', unsafe_allow_html=True)

    st.subheader("Tentang Model")
    st.markdown(
        "- **Algoritma:** XGBoost (`multi:softprob`) dengan bobot kelas seimbang dan tuning RandomizedSearchCV 5-fold\n"
        "- **Pemrosesan:** cleansing, ekstraksi 7 fitur turunan, split 80:20 stratified, normalisasi StandardScaler pada fitur numerik kontinu\n"
        "- **Skor risiko:** probabilitas kelas *Dropout*\n"
        "- **Dataset:** Predict Students' Dropout and Academic Success (4.424 mahasiswa, 36 fitur asli)")
    st.info("**Catatan:** prediksi ini alat bantu, bukan keputusan akhir. Model dilatih pada data satu institusi, "
            "dan fitur semester 1–2 baru tersedia setelah dua semester berjalan.")

st.markdown('<div class="footer">Proyek Prediksi Risiko Putus Studi · XGBoost · Streamlit</div>', unsafe_allow_html=True)

import numpy as np
import pandas as pd

TARGET = "Target"

# Kolom kategorikal (kode numerik) & biner -> TIDAK di-scaling
CATEGORICAL_COLS = [
    "Marital status", "Application mode", "Application order", "Course",
    "Daytime/evening attendance", "Previous qualification", "Nationality",
    "Mother's qualification", "Father's qualification", "Mother's occupation",
    "Father's occupation", "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder", "International",
]

def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan nama kolom: hapus spasi/tab tersembunyi & perbaiki salah ketik."""
    df = df.copy()
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    return df.rename(columns={"Nacionality": "Nationality"})

def _safe_div(a, b):
    return np.where(b > 0, a / np.where(b == 0, 1, b), 0.0)

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ekstraksi fitur turunan dari data akademik semester 1 & 2."""
    df = df.copy()
    e1, a1, g1 = df["Curricular units 1st sem (enrolled)"], df["Curricular units 1st sem (approved)"], df["Curricular units 1st sem (grade)"]
    e2, a2, g2 = df["Curricular units 2nd sem (enrolled)"], df["Curricular units 2nd sem (approved)"], df["Curricular units 2nd sem (grade)"]
    df["Sem1 approval rate"] = _safe_div(a1, e1)
    df["Sem2 approval rate"] = _safe_div(a2, e2)
    df["Total approved"] = a1 + a2
    df["Total enrolled"] = e1 + e2
    df["Average grade"] = (g1 + g2) / 2
    df["Grade change"] = g2 - g1
    df["Approved change"] = a2 - a1
    return df

def numeric_cols(columns):
    """Kolom numerik kontinu yang akan dinormalisasi (semua selain kategorikal & target)."""
    return [c for c in columns if c not in CATEGORICAL_COLS and c != TARGET]

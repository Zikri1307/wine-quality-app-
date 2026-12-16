"""Wine Quality (Red & White) — Aplikasi Streamlit: EDA, Pemodelan, Metrik, Prediksi."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Wine Quality ML", page_icon="🍷", layout="wide")
DATA_PATH = Path(__file__).parent / "data" / "winequality_combined.csv"
TARGET = "quality"

DICTIONARY = {
    "fixed_acidity": "Keasaman tetap", "volatile_acidity": "Keasaman volatil",
    "citric_acid": "Kandungan asam sitrat", "residual_sugar": "Gula sisa",
    "chlorides": "Kandungan klorida", "free_sulfur_dioxide": "SO₂ bebas",
    "total_sulfur_dioxide": "SO₂ total", "density": "Kepadatan",
    "pH": "Tingkat keasaman", "sulphates": "Kandungan sulfat",
    "alcohol": "Kadar alkohol", "quality": "Skor kualitas 0–10 (target)",
    "wine_type": "Jenis wine: 0 = red, 1 = white",
}


@st.cache_data
def load_data(uploaded=None) -> pd.DataFrame:
    return pd.read_csv(uploaded) if uploaded is not None else pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------- Sidebar
st.sidebar.title("🍷 Wine Quality")
page = st.sidebar.radio("Navigasi", ["Ringkasan", "EDA", "Pemodelan & Metrik", "Prediksi"])
up = st.sidebar.file_uploader("Opsional: unggah CSV sendiri", type="csv",
                              help="Harus memiliki kolom 'quality' dan fitur numerik.")
df = load_data(up)
if TARGET not in df.columns:
    st.error(f"Kolom target '{TARGET}' tidak ditemukan pada dataset.")
    st.stop()
features = [c for c in df.columns if c != TARGET]


# ---------------------------------------------------------------- Ringkasan
if page == "Ringkasan":
    st.title("Analisis Dataset Wine Quality (Red & White)")
    st.caption("Sumber: UCI Machine Learning Repository, dataset ID 186 — Vinho Verde, Portugal utara.")
    c = st.columns(4)
    c[0].metric("Baris", f"{len(df):,}")
    c[1].metric("Kolom", df.shape[1])
    c[2].metric("Missing value", int(df.isna().sum().sum()))
    c[3].metric("Baris duplikat", int(df.duplicated().sum()))
    st.subheader("Cuplikan data")
    st.dataframe(df.head(20), width="stretch")
    st.subheader("Kamus data")
    st.table(pd.DataFrame({"Kolom": df.columns, "Tipe": df.dtypes.astype(str).values,
                           "Keterangan": [DICTIONARY.get(k, "-") for k in df.columns]}))


# ---------------------------------------------------------------- EDA
elif page == "EDA":
    st.title("Exploratory Data Analysis")
    t1, t2, t3, t4, t5 = st.tabs(["Statistik", "Kualitas data", "Distribusi", "Korelasi", "Outlier"])

    with t1:
        st.dataframe(df.describe().T.round(3), width="stretch")

    with t2:
        miss = df.isna().sum().rename("missing").to_frame()
        miss["persen"] = (miss["missing"] / len(df) * 100).round(2)
        a, b = st.columns(2)
        a.write("**Missing value per kolom**")
        a.dataframe(miss, width="stretch")
        b.metric("Baris duplikat", int(df.duplicated().sum()))
        b.caption("Duplikat perlu ditinjau sebelum split data agar tidak bocor antara data latih dan uji.")

    with t3:
        st.write("**Distribusi target (quality)**")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        if "wine_type" in df.columns:
            plot_df = df.assign(jenis=df["wine_type"].map({0: "red", 1: "white"}))
            sns.countplot(data=plot_df, x=TARGET, hue="jenis", ax=ax)
        else:
            sns.countplot(data=df, x=TARGET, ax=ax)
        st.pyplot(fig)
        st.info("Mayoritas sampel berada pada quality 5–7; kelas ekstrem sangat sedikit (kelas tidak seimbang).")
        col = st.selectbox("Pilih fitur untuk histogram", [f for f in features if f != "wine_type"])
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.histplot(df[col], kde=True, ax=ax)
        st.pyplot(fig)

    with t4:
        corr = df.select_dtypes("number").corr()
        fig, ax = plt.subplots(figsize=(9, 6.5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
        st.pyplot(fig)
        st.write("**Korelasi terhadap quality**")
        st.dataframe(corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3).to_frame("korelasi"))

    with t5:
        col = st.selectbox("Fitur", [f for f in features if f != "wine_type"], key="box")
        fig, ax = plt.subplots(figsize=(7, 3))
        sns.boxplot(x=df[col], ax=ax)
        st.pyplot(fig)
        q1, q3 = df[col].quantile([.25, .75])
        iqr = q3 - q1
        n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        st.metric("Jumlah outlier (aturan IQR 1,5×)", n_out)


# ---------------------------------------------------------------- Modeling
elif page == "Pemodelan & Metrik":
    st.title("Pemodelan Random Forest & Evaluasi")
    with st.form("cfg"):
        c1, c2, c3 = st.columns(3)
        task = c1.radio("Jenis tugas", ["Klasifikasi", "Regresi"])
        test_size = c2.slider("Porsi data uji", 0.1, 0.4, 0.2, 0.05)
        n_trees = c3.slider("Jumlah pohon", 50, 500, 100, 50)
        o1, o2, o3 = st.columns(3)
        dedup = o1.checkbox("Hapus baris duplikat", value=False)
        balanced = o2.checkbox("Class weight 'balanced' (klasifikasi)", value=False)
        stratify = o3.checkbox("Stratified split (klasifikasi)", value=False)
        go = st.form_submit_button("Latih model", type="primary")

    if go:
        data = df.drop_duplicates() if dedup else df
        X, y = data[features], data[TARGET]
        strat = y if (task == "Klasifikasi" and stratify) else None
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)
        if task == "Klasifikasi":
            est = RandomForestClassifier(n_estimators=n_trees, random_state=42,
                                         class_weight="balanced" if balanced else None, n_jobs=-1)
        else:
            est = RandomForestRegressor(n_estimators=n_trees, random_state=42, n_jobs=-1)
        model = Pipeline([("scaler", StandardScaler()), ("rf", est)])
        with st.spinner("Melatih model..."):
            model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        st.session_state.update(model=model, task=task, features=features,
                                medians=X.median().to_dict(), mins=X.min().to_dict(), maxs=X.max().to_dict(),
                                result=dict(y_te=y_te.values, pred=pred, n_tr=len(X_tr), n_te=len(X_te)))

    if "result" not in st.session_state:
        st.info("Atur konfigurasi lalu klik **Latih model**.")
        st.stop()

    R, task, model = st.session_state["result"], st.session_state["task"], st.session_state["model"]
    y_te, pred = R["y_te"], R["pred"]
    st.caption(f"Data latih: {R['n_tr']:,} baris · Data uji: {R['n_te']:,} baris · Tugas: {task}")

    if task == "Klasifikasi":
        m = st.columns(5)
        m[0].metric("Accuracy", f"{accuracy_score(y_te, pred):.2%}")
        m[1].metric("Precision (weighted)", f"{precision_score(y_te, pred, average='weighted', zero_division=0):.3f}")
        m[2].metric("Recall (weighted)", f"{recall_score(y_te, pred, average='weighted', zero_division=0):.3f}")
        m[3].metric("F1 (weighted)", f"{f1_score(y_te, pred, average='weighted', zero_division=0):.3f}")
        m[4].metric("F1 (macro)", f"{f1_score(y_te, pred, average='macro', zero_division=0):.3f}")
        st.caption("F1 macro menurun jika kelas minoritas (quality 3, 4, 9) tidak terdeteksi — "
                   "accuracy saja tidak cukup pada data tidak seimbang.")
        a, b = st.columns(2)
        labels = sorted(set(y_te) | set(pred))
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        sns.heatmap(confusion_matrix(y_te, pred, labels=labels), annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
        a.pyplot(fig)
        rep = pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0)).T
        b.write("**Laporan per kelas**")
        b.dataframe(rep.round(3), width="stretch")
    else:
        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        m = st.columns(3)
        m[0].metric("MAE", f"{mean_absolute_error(y_te, pred):.3f}")
        m[1].metric("RMSE", f"{rmse:.3f}")
        m[2].metric("R²", f"{r2_score(y_te, pred):.3f}")
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.scatter(y_te, pred, alpha=.3)
        ax.plot([3, 9], [3, 9], "r--")
        ax.set_xlabel("Aktual"); ax.set_ylabel("Prediksi")
        st.pyplot(fig)

    st.subheader("Feature importance")
    imp = pd.Series(model.named_steps["rf"].feature_importances_, index=st.session_state["features"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    imp.plot.barh(ax=ax)
    st.pyplot(fig)


# ---------------------------------------------------------------- Prediksi
else:
    st.title("Prediksi Kualitas Wine")
    if "model" not in st.session_state:
        st.info("Latih model terlebih dahulu di halaman **Pemodelan & Metrik**.")
        st.stop()
    S = st.session_state
    vals = {}
    cols = st.columns(3)
    for i, f in enumerate(S["features"]):
        lo, hi, med = S["mins"][f], S["maxs"][f], S["medians"][f]
        if f == "wine_type":
            vals[f] = cols[i % 3].selectbox("wine_type (0 = red, 1 = white)", [0, 1], index=int(med))
        else:
            vals[f] = cols[i % 3].number_input(f, float(lo), float(hi), float(med), step=(hi - lo) / 100 or 0.01,
                                               format="%.4f")
    if st.button("Prediksi", type="primary"):
        p = S["model"].predict(pd.DataFrame([vals]))[0]
        st.success(f"Prediksi quality: **{p:.0f}**" if S["task"] == "Klasifikasi"
                   else f"Prediksi quality: **{p:.2f}** (≈ {round(p)})")

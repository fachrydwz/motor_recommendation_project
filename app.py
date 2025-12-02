
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

st.set_page_config(page_title="CBR Rekomendasi Motor", layout="wide")
st.title("🔎 Sistem Rekomendasi Motor — Case-Based Reasoning (CBR) F R Y")
st.write("Masukkan preferensi kamu, sistem akan mencari kasus serupa di database dan merekomendasikan motor.")

# Load dataset
DATA_PATH = "motor_recommendation.csv"
@st.cache_data
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

df = load_data()

with st.expander("Lihat dataset (contoh)"):
    st.dataframe(df)

# Preprocessing for similarity
@st.cache_resource
def prepare_encoder_scaler(df):
    # We'll encode categorical features and scale numerical-like features (but our dataset has categorical formatted values)
    # Columns: Kebutuhan, Budget, Jarak_Tempuh, Transmisi, Tinggi_Badan, Muatan_Sering, Rekomendasi_Motor
    X = df.drop(columns=["Rekomendasi_Motor"])
    # For Tinggi_Badan, convert range to median numeric
    def parse_height(h):
        try:
            if isinstance(h, str) and "-" in h:
                a,b = h.split("-")
                return (int(a)+int(b))/2
            else:
                return float(h)
        except:
            return np.nan
    X["Tinggi_Badan_Num"] = X["Tinggi_Badan"].apply(parse_height)
    X = X.drop(columns=["Tinggi_Badan"])
    # Categorical columns
    cat_cols = ["Kebutuhan","Budget","Jarak_Tempuh","Transmisi","Muatan_Sering"]
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    ohe.fit(X[cat_cols])
    X_cat = ohe.transform(X[cat_cols])
    scaler = StandardScaler()
    X_num = scaler.fit_transform(X[["Tinggi_Badan_Num"]])
    X_proc = np.hstack([X_cat, X_num])
    return ohe, scaler, X_proc

ohe, scaler, X_proc = prepare_encoder_scaler(df)

# Sidebar for user input
st.sidebar.header("Input Preferensi Kamu")
kebutuhan = st.sidebar.selectbox("Kebutuhan", sorted(df["Kebutuhan"].unique()), index=0)
budget = st.sidebar.selectbox("Budget", sorted(df["Budget"].unique()), index=0)
jarak = st.sidebar.selectbox("Jarak Tempuh", sorted(df["Jarak_Tempuh"].unique()), index=0)
transmisi = st.sidebar.selectbox("Transmisi", sorted(df["Transmisi"].unique()), index=0)
muatan = st.sidebar.selectbox("Frekuensi Muatan (Sering/Jarang)", sorted(df["Muatan_Sering"].unique()), index=0)
tinggi = st.sidebar.slider("Tinggi Badan (cm)", 140, 205, 170)

# Build user vector
def build_user_vector(ohe, scaler, kebutuhan, budget, jarak, transmisi, muatan, tinggi):
    cat = [[kebutuhan, budget, jarak, transmisi, muatan]]
    cat_enc = ohe.transform(cat)
    num = scaler.transform([[tinggi]])
    vec = np.hstack([cat_enc, num])
    return vec

user_vec = build_user_vector(ohe, scaler, kebutuhan, budget, jarak, transmisi, muatan, tinggi)

# Compute similarities
sims = cosine_similarity(user_vec, X_proc)[0]
df["similarity"] = sims
topk = st.sidebar.slider("Tampilkan top K hasil serupa", 1, 10, 3)

topk_df = df.sort_values("similarity", ascending=False).head(topk)

st.subheader("Hasil Kasus Serupa (Top {})".format(topk))
st.table(topk_df[["Kebutuhan","Budget","Jarak_Tempuh","Transmisi","Tinggi_Badan","Muatan_Sering","Rekomendasi_Motor","similarity"]].reset_index(drop=True))

# Recommendation by majority vote among topk
recommended = topk_df["Rekomendasi_Motor"].mode().iloc[0]
st.markdown(f"### ✅ Rekomendasi Motor: **{recommended}**")

st.info("Penjelasan singkat: sistem mencari kasus di dataset yang paling mirip dengan preferensi kamu (berdasarkan kombinasi fitur kategorikal & tinggi badan). Rekomendasi diambil dari motor yang paling sering muncul di kasus paling mirip.")

st.markdown("---")
st.subheader("Analisis dataset (statistik singkat)")
st.write(df["Rekomendasi_Motor"].value_counts())

st.markdown("### Simpan / Download hasil")
if st.button("Download rekomendasi TopK sebagai CSV"):
    out_path = "recommendation_topk.csv"
    topk_df.to_csv(out_path, index=False)
    with open(out_path, "rb") as f:
        st.download_button("Klik untuk download CSV TopK", data=f, file_name=out_path, mime="text/csv")



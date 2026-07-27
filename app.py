import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Dashboard Data Mining UAS",
    page_icon="📊",
    layout="wide"
)

# --- HEADER UTAMA ---
st.title("📊 Aplikasi Data Mining & Machine Learning")
st.markdown("""
Aplikasi ini dikembangkan untuk memenuhi tugas **UAS Data Mining (SIF304)**.
* **Nama:** Shella Salsabila
* **NIM:** 23146051
""")

st.divider()

# --- SIDEBAR NAVIGASI ---
st.sidebar.header("📌 Navigasi Modul")
modul = st.sidebar.radio(
    "Pilih Modul Analisis:",
    ["1. Clustering (Deteksi Zona Sepi Gerai Kopi)", "2. Klasifikasi (Prediksi Diabetes)"]
)

# ==========================================
# MODUL 1: CLUSTERING GERAI KOPI
# ==========================================
if modul == "1. Clustering (Deteksi Zona Sepi Gerai Kopi)":
    st.header("☕ Modul 1: Deteksi Zona Sepi Gerai Kopi (K-Means)")
    st.write("Analisis persebaran lokasi gerai kopi untuk mengidentifikasi area yang berpotensi sepi berdasarkan koordinat dan indikator lalu lintas.")
    
    try:
        # Load dataset gerai kopi
        df_kopi = pd.read_csv("data/gerai_kopi.csv")
        
        # Fitur yang digunakan berdasarkan kolom CSV kamu
        feature_cols = ['x', 'y', 'population_density', 'traffic_flow', 'competitor_count', 'is_commercial']
        X_kopi = df_kopi[feature_cols]
        
        # Standarisasi Data
        scaler_kopi = StandardScaler()
        X_scaled_kopi = scaler_kopi.fit_transform(X_kopi)
        
        # Modeling K-Means (misal: 3 Klaster)
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        df_kopi['Cluster'] = kmeans.fit_predict(X_scaled_kopi)
        
        # TAB TAMPILAN
        tab1, tab2 = st.tabs(["🗺️ Visualisasi Peta Klaster", "📍 Cek Klaster Lokasi Baru"])
        
        with tab1:
            st.subheader("Visualisasi Persebaran Gerai Kopi")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.scatterplot(
                data=df_kopi, 
                x='x', 
                y='y', 
                hue='Cluster', 
                palette='viridis', 
                s=70, 
                ax=ax
            )
            ax.set_title("Persebaran Koordinat (x, y) Berdasarkan Klaster")
            ax.set_xlabel("Koordinat X")
            ax.set_ylabel("Koordinat Y")
            st.pyplot(fig)
            
            st.subheader("Data Hasil Clustering")
            st.dataframe(df_kopi.head(10), use_container_width=True)
            
        with tab2:
            st.subheader("Prediksi Klaster untuk Koordinat Baru")
            input_x = st.number_input("Koordinat X:", value=float(df_kopi['x'].mean()))
            input_y = st.number_input("Koordinat Y:", value=float(df_kopi['y'].mean()))
            input_pop = st.number_input("Kepadatan Penduduk (Population Density):", value=float(df_kopi['population_density'].mean()))
            input_traffic = st.number_input("Arus Lalu Lintas (Traffic Flow):", value=float(df_kopi['traffic_flow'].mean()))
            input_comp = st.number_input("Jumlah Kompetitor (Competitor Count):", value=int(df_kopi['competitor_count'].mode()[0]))
            input_comm = st.selectbox("Area Komersial (1 = Ya, 0 = Tidak):", [1, 0])
            
            if st.button("Prediksi Klaster"):
                input_data = np.array([[input_x, input_y, input_pop, input_traffic, input_comp, input_comm]])
                input_scaled = scaler_kopi.transform(input_data)
                pred_cluster = kmeans.predict(input_scaled)[0]
                
                st.success(f"📍 Lokasi ini masuk ke dalam **Klaster {pred_cluster}**")

    except Exception as e:
        st.error(f"Gagal memuat dataset gerai kopi. Pastikan file 'gerai_kopi.csv' ada di folder 'data/'.\nError: {e}")

# ==========================================
# MODUL 2: KLASIFIKASI DIABETES
# ==========================================
elif modul == "2. Klasifikasi (Prediksi Diabetes)":
    st.header("🩸 Modul 2: Prediksi Diabetes (Random Forest Classifier)")
    st.write("Klasifikasi kemungkinan seseorang terkena diabetes berdasarkan indikator medis.")
    
    try:
        # Load dataset diabetes
        df_diabetes = pd.read_csv("data/diabetes.csv")
        
        # Memisahkan Fitur dan Target
        X_diab = df_diabetes.drop('Outcome', axis=1)
        y_diab = df_diabetes['Outcome']
        
        # Train Test Split
        X_train, X_test, y_train, y_test = train_test_split(X_diab, y_diab, test_size=0.2, random_state=42)
        
        # Model Random Forest
        rf_model = RandomForestClassifier(random_state=42)
        rf_model.fit(X_train, y_train)
        
        y_pred = rf_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        st.metric(label="Akurasi Model", value=f"{acc * 100:.2f}%")
        
        st.subheader("Form Input Pasien Baru")
        col1, col2 = st.columns(2)
        
        with col1:
            preg = st.number_input("Pregnancies:", min_value=0, max_value=20, value=1)
            glu = st.number_input("Glucose:", min_value=0, max_value=200, value=120)
            bp = st.number_input("BloodPressure:", min_value=0, max_value=150, value=70)
            skin = st.number_input("SkinThickness:", min_value=0, max_value=100, value=20)
            
        with col2:
            ins = st.number_input("Insulin:", min_value=0, max_value=900, value=80)
            bmi = st.number_input("BMI:", min_value=0.0, max_value=70.0, value=25.0)
            dpf = st.number_input("DiabetesPedigreeFunction:", min_value=0.0, max_value=3.0, value=0.5)
            age = st.number_input("Age:", min_value=1, max_value=120, value=30)
            
        if st.button("Prediksi Risiko Diabetes"):
            input_pasien = np.array([[preg, glu, bp, skin, ins, bmi, dpf, age]])
            hasil_prediksi = rf_model.predict(input_pasien)[0]
            
            if hasil_prediksi == 1:
                st.error("⚠️ Hasil Prediksi: **Berisiko Diabetes (Positif)**")
            else:
                st.success("✅ Hasil Prediksi: **Tidak Berisiko Diabetes (Negatif)**")
                
    except Exception as e:
        st.error(f"Gagal memuat dataset diabetes. Pastikan file 'diabetes.csv' ada di folder 'data/'.\nError: {e}")

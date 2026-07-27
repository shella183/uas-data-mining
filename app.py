import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Modules
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Folium untuk Peta Interaktif
import folium
from streamlit_folium import st_folium

# Set Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="UAS Data Mining - App",
    page_icon="📊",
    layout="wide"
)

# Sidebar Navigation
st.sidebar.title("📌 Navigasi Menu")
menu = st.sidebar.radio(
    "Pilih Modul Proyek:",
    ["A. Klasifikasi Diabetes", "B. Clustering Gerai Kopi & Zona Sepi"]
)

st.sidebar.markdown("---")
st.sidebar.info("UAS Data Mining (SIF304)\nDosen: Teuku Rizky Noviandy, S.Kom., M.Kom.")

# ==============================================================================
# BAGIAN A: KLASIFIKASI DIABETES
# ==============================================================================
if menu == "A. Klasifikasi Diabetes":
    st.title("🩺 Prediksi Risiko Diabetes Berdasarkan Data Pasien")
    st.markdown("""
    **Deskripsi Proyek:**  
    Modul ini mengimplementasikan algoritma Machine Learning Supervised (**KNN, Naïve Bayes, dan Decision Tree**) 
    untuk memprediksi apakah seorang pasien berisiko mengidap diabetes berdasarkan fitur-fitur medis yang diberikan.
    """)
    st.markdown("---")

    # Load Dataset Diabetes
    @st.cache_data
    def load_data_diabetes():
        # Gantilah path jika file berada di lokasi berbeda
        try:
            df = pd.read_csv("data/diabetes.csv")
        except:
            # Fallback jika dijalankan tanpa subfolder
            df = pd.read_csv("diabetes.csv")
        return df

    try:
        df_diabetes = load_data_diabetes()
        
        # Tabs Tampilan
        tab1, tab2, tab3 = st.tabs(["📊 Data & Evaluasi Model", "🔍 Visualisasi Confusion Matrix", "🤖 Prediksi Pasien Baru"])
        
        # Preprocessing Data
        X = df_diabetes.drop('Outcome', axis=1)
        y = df_diabetes['Outcome']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Inisialisasi Models
        models = {
            "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
            "Naïve Bayesian": GaussianNB(),
            "Decision Tree": DecisionTreeClassifier(random_state=42)
        }

        # Train & Evaluate Models
        results = {}
        confusion_matrices = {}
        trained_models = {}

        for name, model in models.items():
            if name == "K-Nearest Neighbors (KNN)":
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
            trained_models[name] = model
            confusion_matrices[name] = confusion_matrix(y_test, y_pred)
            results[name] = {
                "Akurasi": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred),
                "Recall": recall_score(y_test, y_pred),
                "F1-Score": f1_score(y_test, y_pred)
            }

        with tab1:
            st.subheader("Preview Dataset Diabetes")
            st.dataframe(df_diabetes.head(10), use_container_width=True)
            
            st.subheader("📈 Metrik Evaluasi Perbandingan Model")
            metrics_df = pd.DataFrame(results).T
            st.dataframe(metrics_df.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)

        with tab2:
            st.subheader("Visualisasi Confusion Matrix")
            col1, col2, col3 = st.columns(3)
            cols = [col1, col2, col3]
            
            for idx, (name, cm) in enumerate(confusion_matrices.items()):
                with cols[idx]:
                    st.write(f"**{name}**")
                    fig, ax = plt.subplots(figsize=(4, 3))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                                xticklabels=['Negatif', 'Positif'],
                                yticklabels=['Negatif', 'Positif'])
                    plt.ylabel('Actual')
                    plt.xlabel('Predicted')
                    st.pyplot(fig)

        with tab3:
            st.subheader("Form Input Parameter Pasien")
            
            selected_model_name = st.selectbox("Pilih Algoritma Model untuk Prediksi:", list(models.keys()))
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                pregnancies = st.number_input("Pregnancies (Jumlah Kehamilan)", min_value=0, max_value=20, value=1)
                glucose = st.number_input("Glucose (Kadar Glukosa)", min_value=0, max_value=300, value=120)
                blood_pressure = st.number_input("Blood Pressure (Tekanan Darah)", min_value=0, max_value=150, value=70)
            with col_b:
                skin_thickness = st.number_input("Skin Thickness (Ketebalan Lipatan Kulit)", min_value=0, max_value=100, value=20)
                insulin = st.number_input("Insulin", min_value=0, max_value=900, value=79)
                bmi = st.number_input("BMI (Indeks Massa Tubuh)", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
            with col_c:
                dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
                age = st.number_input("Age (Usia)", min_value=1, max_value=120, value=33)

            if st.button("🚀 Prediksi Status Diabetes"):
                input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
                
                selected_model = trained_models[selected_model_name]
                if selected_model_name == "K-Nearest Neighbors (KNN)":
                    input_data_scaled = scaler.transform(input_data)
                    prediction = selected_model.predict(input_data_scaled)
                else:
                    prediction = selected_model.predict(input_data)
                
                st.markdown("---")
                if prediction[0] == 1:
                    st.error(f"⚠️ **Hasil Prediksi ({selected_model_name}):** Pasien diprediksi **MENGIDAP DIABETES (Positif)**.")
                else:
                    st.success(f"✅ **Hasil Prediksi ({selected_model_name}):** Pasien diprediksi **TIDAK MENGIDAP DIABETES (Negatif)**.")

    except Exception as e:
        st.error(f"Gagal memuat dataset diabetes. Pastikan file 'diabetes.csv' berada di folder 'data/'. Error: {e}")

# ==============================================================================
# BAGIAN B: CLUSTERING GERAI KOPI & ZONA SEPI
# ==============================================================================
elif menu == "B. Clustering Gerai Kopi & Zona Sepi":
    st.title("☕ Analisis Klaster Lokasi Gerai Kopi dan Deteksi Zona Sepi")
    st.markdown("""
    **Deskripsi Proyek:**  
    Modul ini memanfaatkan teknik Unsupervised Learning (**K-Means Clustering**) untuk menganalisis persebaran gerai kopi 
    berdasarkan titik koordinat geografis (latitude & longitude) serta atribut pendukungnya, guna mengidentifikasi zona potensial rendah (Zona Sepi).
    """)
    st.markdown("---")

    @st.cache_data
    def load_data_kopi():
        try:
            df = pd.read_csv("data/gerai_kopi.csv")
        except:
            df = pd.read_csv("gerai_kopi.csv")
        return df

    try:
        df_kopi = load_data_kopi()
        
        tab_c1, tab_c2 = st.tabs(["🗺️ Visualisasi Peta Klaster", "📍 Cek Klaster Lokasi Baru"])

        # Identifikasi Kolom Koordinat & Fitur
        # Penyesuaian nama kolom koordinat umum
        lat_col = [col for col in df_kopi.columns if 'lat' in col.lower()][0]
        lon_col = [col for col in df_kopi.columns if 'long' in col.lower() or 'lng' in col.lower()][0]

        # Slider Jumlah Klaster (Default K=3)
        st.sidebar.subheader("⚙️ Parameter K-Means")
        n_clusters = st.sidebar.slider("Jumlah Klaster (K):", min_value=2, max_value=6, value=3)

        # Proses Clustering pada Koordinat & Fitur
        feature_cols = [c for c in df_kopi.select_dtypes(include=[np.number]).columns]
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df_kopi['Cluster'] = kmeans.fit_predict(df_kopi[feature_cols])

        # Menentukan Klaster mana yang merupakan "Zona Sepi" 
        # (Misal berdasarkan jumlah gerai paling sedikit per klaster)
        cluster_counts = df_kopi['Cluster'].value_counts()
        zona_sepi_cluster = cluster_counts.idxmin()

        with tab_c1:
            st.subheader("Peta Persebaran Klaster Gerai Kopi")
            st.write(f"🔴 **Catatan:** Klaster **{zona_sepi_cluster}** diidentifikasi sebagai **Zona Sepi / Potensi Rendah** (Kepadatan gerai paling rendah).")

            # Inisialisasi Peta Folium
            avg_lat = df_kopi[lat_col].mean()
            avg_lon = df_kopi[lon_col].mean()
            m = folium.Map(location=[avg_lat, avg_lon], zoom_start=12)

            colors = ['blue', 'green', 'purple', 'orange', 'darkred', 'cadetblue']

            for _, row in df_kopi.iterrows():
                cluster_id = int(row['Cluster'])
                color = 'red' if cluster_id == zona_sepi_cluster else colors[cluster_id % len(colors)]
                label_zona = " (ZONA SEPI)" if cluster_id == zona_sepi_cluster else ""
                
                folium.CircleMarker(
                    location=[row[lat_col], row[lon_col]],
                    radius=6,
                    popup=f"Klaster {cluster_id}{label_zona}",
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.7
                ).add_to(m)

            st_folium(m, width=1000, height=500)

            st.subheader("Preview Data Terklaster")
            st.dataframe(df_kopi, use_container_width=True)

        with tab_c2:
            st.subheader("Input Lokasi Baru / Calon Gerai")
            st.write("Masukkan parameter untuk mengetahui ke dalam klaster mana lokasi baru ini dikategorikan:")

            input_features = []
            col_list = st.columns(2)
            
            for idx, col_name in enumerate(feature_cols):
                with col_list[idx % 2]:
                    val = st.number_input(
                        f"Input {col_name}", 
                        value=float(df_kopi[col_name].mean()),
                        format="%.5f" if 'lat' in col_name.lower() or 'lon' in col_name.lower() else "%.2f"
                    )
                    input_features.append(val)

            if st.button("📍 Analisis Klaster Lokasi"):
                new_data = np.array([input_features])
                predicted_cluster = kmeans.predict(new_data)[0]

                st.markdown("---")
                if predicted_cluster == zona_sepi_cluster:
                    st.warning(f"⚠️ **Hasil Prediksi:** Lokasi baru masuk ke dalam **Klaster {predicted_cluster}** yang tergolong **ZONA SEPI / POTENSI RENDAH**.")
                else:
                    st.success(f"🎉 **Hasil Prediksi:** Lokasi baru masuk ke dalam **Klaster {predicted_cluster}** yang tergolong **ZONA RAMAI / POTENSIAL**.")

    except Exception as e:
        st.error(f"Gagal memuat dataset gerai kopi. Pastikan file 'gerai_kopi.csv' berada di folder 'data/'. Error: {e}")
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.cluster import KMeans
st.set_page_config(page_title="Student Performance Dashboard", page_icon="🎓", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("Cleaned_Students_Performance (1).csv")
    df['gender'] = df['gender'].map({0: 'Female', 1: 'Male'})
    df['lunch'] = df['lunch'].map({1: 'Standard', 0: 'Free/Reduced'})
    df['test_preparation_course'] = df['test_preparation_course'].map({1: 'Completed', 0: 'None'})
    
    return df

df_raw = load_data()

# ==========================================
# 2. SIDEBAR & INTERACTIVE FILTERS (Poin 31-33)
# ==========================================
st.sidebar.header("🎛️ Filter Data")

# Filter Kategori
selected_gender = st.sidebar.multiselect("Gender", options=df_raw['gender'].unique(), default=df_raw['gender'].unique())
selected_race = st.sidebar.multiselect("Race/Ethnicity", options=df_raw['race_ethnicity'].unique(), default=df_raw['race_ethnicity'].unique())
selected_parent = st.sidebar.multiselect("Parental Education", options=df_raw['parental_level_of_education'].unique(), default=df_raw['parental_level_of_education'].unique())
selected_lunch = st.sidebar.multiselect("Lunch", options=df_raw['lunch'].unique(), default=df_raw['lunch'].unique())
selected_prep = st.sidebar.multiselect("Test Preparation", options=df_raw['test_preparation_course'].unique(), default=df_raw['test_preparation_course'].unique())

# Slider Rentang Skor
min_score, max_score = st.sidebar.slider("Rentang Average Score", int(df_raw['average_score'].min()), int(df_raw['average_score'].max()), (0, 100))

# Selectbox Subjek untuk Grafik Dinamis
subject_sel = st.sidebar.selectbox("Pilih Mata Pelajaran Utama", ['average_score', 'math_score', 'reading_score', 'writing_score'])

# Terapkan Filter
df = df_raw[
    (df_raw['gender'].isin(selected_gender)) &
    (df_raw['race_ethnicity'].isin(selected_race)) &
    (df_raw['parental_level_of_education'].isin(selected_parent)) &
    (df_raw['lunch'].isin(selected_lunch)) &
    (df_raw['test_preparation_course'].isin(selected_prep)) &
    (df_raw['average_score'] >= min_score) &
    (df_raw['average_score'] <= max_score)
]

st.title("🎓 Student Performance Analytics Dashboard")
st.markdown("Visualisasi interaktif performa siswa berdasarkan demografi, latar belakang, dan nilai tes.")

# ==========================================
# 3. METRIC CARDS (Poin 34)
# ==========================================
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Siswa", len(df))
col2.metric(f"Rata-rata {subject_sel.split('_')[0].title()}", round(df[subject_sel].mean(), 2))
col3.metric("Nilai Tertinggi", round(df[subject_sel].max(), 2))
col4.metric("Nilai Terendah", round(df[subject_sel].min(), 2))
st.divider()

# ==========================================
# 4. MEMBUAT TABS UNTUK 40 GRAFIK
# ==========================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Distribusi Nilai", 
    "👫 Gender & Etnis", 
    "🎓 Latar Belakang", 
    "🔗 Korelasi", 
    "📈 Multivariat", 
    "🏆 Analisis Lanjutan & Data"
])

# Melted data untuk grafik yang butuh 3 subjek sekaligus
df_melted = df.melt(id_vars=['gender', 'race_ethnicity', 'parental_level_of_education', 'lunch', 'test_preparation_course'], 
                    value_vars=['math_score', 'reading_score', 'writing_score'],
                    var_name='subject', value_name='score')

# --- TAB 1: DISTRIBUSI (Poin 1-5) ---
with tab1:
    st.header("Distribusi dan Sebaran Skor")
    c1, c2 = st.columns(2)
    
    # 1. Histogram Rata-rata Skor
    fig1 = px.histogram(df, x="average_score", marginal="box", title="1. Distribusi Rata-rata Skor", color_discrete_sequence=['#636EFA'])
    c1.plotly_chart(fig1, use_container_width=True)

    # 2. Histogram Per Mata Pelajaran
    fig2 = px.histogram(df_melted, x="score", color="subject", barmode="overlay", title="2. Histogram 3 Mata Pelajaran")
    c2.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    # 3. Box Plot 3 Mata Pelajaran
    fig3 = px.box(df_melted, x="subject", y="score", color="subject", title="3. Box Plot 3 Mata Pelajaran")
    c3.plotly_chart(fig3, use_container_width=True)

    # 4. Violin Plot Skor per Gender
    fig4 = px.violin(df, x="gender", y=subject_sel, color="gender", box=True, points="all", title=f"4. Violin Plot {subject_sel} per Gender")
    c4.plotly_chart(fig4, use_container_width=True)

    # 5. KDE Rata-rata Skor
    try:
        hist_data = [df['average_score'].dropna()]
        fig5 = ff.create_distplot(hist_data, ['Average Score'], show_hist=False)
        fig5.update_layout(title="5. KDE (Kernel Density Estimate) Rata-rata Skor")
        st.plotly_chart(fig5, use_container_width=True)
    except:
        st.warning("Data tidak cukup untuk membuat KDE Plot.")


# --- TAB 2: GENDER & ETNIS (Poin 6-13) ---
with tab2:
    st.header("Analisis Demografi (Gender & Kelompok Etnis)")
    
    st.subheader("Analisis Gender")
    c1, c2 = st.columns(2)
    # 6. Donut Chart Gender
    fig6 = px.pie(df, names='gender', hole=0.4, title="6. Proporsi Gender")
    c1.plotly_chart(fig6, use_container_width=True)

    # 7. Grouped Bar Skor per Gender
    fig7 = px.histogram(df_melted, x="subject", y="score", color="gender", barmode="group", histfunc="avg", title="7. Rata-rata Skor per Mata Pelajaran & Gender")
    c2.plotly_chart(fig7, use_container_width=True)

    c3, c4 = st.columns(2)
    # 8. Box Plot Gender
    fig8 = px.box(df, x="gender", y=subject_sel, color="gender", title=f"8. Box Plot {subject_sel} per Gender (Outlier)")
    c3.plotly_chart(fig8, use_container_width=True)

    # 9. Stacked Bar Gender vs Test Prep
    gender_prep = pd.crosstab(df['gender'], df['test_preparation_course']).reset_index()
    fig9 = px.bar(gender_prep, x="gender", y=["Completed", "None"], title="9. Gender vs Persiapan Tes")
    c4.plotly_chart(fig9, use_container_width=True)

    st.divider()
    st.subheader("Analisis Etnis/Kelompok")
    c5, c6 = st.columns(2)
    
    # 10. Bar Chart Populasi Etnis
    fig10 = px.histogram(df, x="race_ethnicity", color="race_ethnicity", title="10. Jumlah Siswa per Grup Etnis").update_xaxes(categoryorder='total descending')
    c5.plotly_chart(fig10, use_container_width=True)

    # 11. Grouped Bar Rata-rata Skor per Etnis
    fig11 = px.histogram(df_melted, x="race_ethnicity", y="score", color="subject", barmode="group", histfunc="avg", title="11. Rata-rata Skor per Etnis")
    c6.plotly_chart(fig11, use_container_width=True)

    c7, c8 = st.columns(2)
    # 12. Heatmap Etnis vs Skor
    heatmap_data = df.groupby('race_ethnicity')[['math_score', 'reading_score', 'writing_score']].mean()
    fig12 = px.imshow(heatmap_data, text_auto=".1f", aspect="auto", color_continuous_scale="Viridis", title="12. Heatmap Rata-rata Skor antar Etnis")
    c7.plotly_chart(fig12, use_container_width=True)

    # 13. Radar Chart Profil Etnis
    fig13 = go.Figure()
    for race in heatmap_data.index:
        fig13.add_trace(go.Scatterpolar(
            r=heatmap_data.loc[race].values.tolist() + [heatmap_data.loc[race].values[0]],
            theta=heatmap_data.columns.tolist() + [heatmap_data.columns[0]],
            fill='toself', name=race
        ))
    fig13.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), title="13. Radar Chart Perbandingan Profil Skor Etnis")
    c8.plotly_chart(fig13, use_container_width=True)


# --- TAB 3: LATAR BELAKANG (Poin 14-20) ---
with tab3:
    st.header("Pengaruh Sosial Ekonomi & Pendidikan")
    
    c1, c2 = st.columns(2)
    # 14. Horizontal Bar Pendidikan Ortu
    parent_score = df.groupby('parental_level_of_education')['average_score'].mean().reset_index().sort_values('average_score')
    fig14 = px.bar(parent_score, x="average_score", y="parental_level_of_education", orientation='h', title="14. Rata-rata Skor vs Pendidikan Orang Tua")
    c1.plotly_chart(fig14, use_container_width=True)

    # 15. Stacked Bar - Pendidikan vs Distribusi Nilai
    # Kategori Nilai: <50 (Rendah), 50-75 (Sedang), >75 (Tinggi)
    df['score_category'] = pd.cut(df['average_score'], bins=[0, 50, 75, 100], labels=['Rendah', 'Sedang', 'Tinggi'])
    score_cat_df = pd.crosstab(df['parental_level_of_education'], df['score_category']).reset_index()
    fig15 = px.bar(score_cat_df, x="parental_level_of_education", y=['Rendah', 'Sedang', 'Tinggi'], title="15. Distribusi Kategori Nilai vs Pendidikan Orang Tua")
    c2.plotly_chart(fig15, use_container_width=True)

    c3, c4 = st.columns(2)
    # 16. Scatter Jitter/Strip Pendidikan vs Average Score
    fig16 = px.strip(df, x="parental_level_of_education", y="average_score", color="parental_level_of_education", title="16. Sebaran Skor per Pendidikan Ortu")
    c3.plotly_chart(fig16, use_container_width=True)

    # 17. Bar Chart Lunch
    fig17 = px.histogram(df, x="lunch", y="average_score", color="lunch", histfunc="avg", title="17. Rata-rata Skor: Standard vs Free/Reduced Lunch")
    c4.plotly_chart(fig17, use_container_width=True)

    c5, c6 = st.columns(2)
    # 18 & 19. Kombinasi Lunch x Test Prep
    fig18 = px.histogram(df, x="test_preparation_course", y="average_score", color="lunch", barmode="group", histfunc="avg", title="18 & 19. Rata-rata Skor Kombinasi Lunch & Test Prep")
    c5.plotly_chart(fig18, use_container_width=True)

    # 20. Side-by-side Box Plot Prep
    fig20 = px.box(df_melted, x="subject", y="score", color="test_preparation_course", title="20. Box Plot: Ikut Persiapan vs Tidak (Tiap Subjek)")
    c6.plotly_chart(fig20, use_container_width=True)


# --- TAB 4: KORELASI (Poin 21-25) ---
with tab4:
    st.header("Hubungan Antar Variabel Numerik")
    c1, c2, c3 = st.columns(3)
    
    # 21. Math vs Reading
    fig21 = px.scatter(df, x="math_score", y="reading_score", color="gender", trendline="ols", title="21. Math vs Reading (Gender)")
    c1.plotly_chart(fig21, use_container_width=True)

    # 22. Math vs Writing
    fig22 = px.scatter(df, x="math_score", y="writing_score", color="race_ethnicity", title="22. Math vs Writing (Ethnicity)")
    c2.plotly_chart(fig22, use_container_width=True)

    # 23. Reading vs Writing
    fig23 = px.scatter(df, x="reading_score", y="writing_score", color="test_preparation_course", title="23. Reading vs Writing (Test Prep)")
    c3.plotly_chart(fig23, use_container_width=True)

    c4, c5 = st.columns(2)
    # 24. Correlation Heatmap
    corr = df[['math_score', 'reading_score', 'writing_score', 'average_score']].corr()
    fig24 = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="24. Heatmap Korelasi Skor")
    c4.plotly_chart(fig24, use_container_width=True)

    # 25. Pair Plot / Scatter Matrix
    fig25 = px.scatter_matrix(df, dimensions=['math_score', 'reading_score', 'writing_score'], color="gender", title="25. Pair Plot Matrix")
    c5.plotly_chart(fig25, use_container_width=True)


# --- TAB 5: MULTIVARIAT (Poin 26-30) ---
with tab5:
    st.header("Analisis Multivariat Lanjutan")
    
    # 26. Facet Grid
    fig26 = px.histogram(df, x="average_score", facet_row="gender", facet_col="lunch", color="gender", title="26. Facet Grid Distribusi Skor (Gender x Lunch)")
    st.plotly_chart(fig26, use_container_width=True)

    c1, c2 = st.columns(2)
    # 27. Bubble Chart Etnis vs Skor
    bubble_data = df.groupby('race_ethnicity').agg(
        math=('math_score', 'mean'), reading=('reading_score', 'mean'), count=('gender', 'count')
    ).reset_index()
    fig27 = px.scatter(bubble_data, x="math", y="reading", size="count", color="race_ethnicity", text="race_ethnicity", size_max=60, title="27. Bubble Chart (Ukuran = Jumlah Siswa)")
    c1.plotly_chart(fig27, use_container_width=True)

    # 28. Grouped Box Plot Etnis x Gender
    fig28 = px.box(df, x="race_ethnicity", y="average_score", color="gender", title="28. Box Plot Etnis x Gender")
    c2.plotly_chart(fig28, use_container_width=True)

    c3, c4 = st.columns(2)
    # 29. Sunburst Chart
    fig29 = px.sunburst(df, path=['gender', 'race_ethnicity', 'lunch'], values='average_score', title="29. Sunburst Chart Hierarki")
    c3.plotly_chart(fig29, use_container_width=True)

    # 30. Treemap
    fig30 = px.treemap(df, path=['parental_level_of_education', 'test_preparation_course'], title="30. Treemap Proporsi Siswa")
    c4.plotly_chart(fig30, use_container_width=True)


# --- TAB 6: BONUS & FITUR INTERAKTIF (Poin 35-40) ---
with tab6:
    st.header("Fitur Interaktif & Analisis Machine Learning Sederhana")
    
    # 37. Persentase Lulus
    c1, c2 = st.columns(2)
    lulus_threshold = st.slider("Batas Nilai Lulus", 0, 100, 70)
    df['status'] = np.where(df['average_score'] >= lulus_threshold, 'Lulus', 'Gagal')
    fig37 = px.pie(df, names='status', color='status', color_discrete_map={'Lulus':'#00CC96', 'Gagal':'#EF553B'}, title=f"37. Persentase Lulus (Batas: {lulus_threshold})")
    c1.plotly_chart(fig37, use_container_width=True)

    # 39. CDF (Cumulative Distribution Function)
    fig39 = px.ecdf(df, x="average_score", color="gender", title="39. Cumulative Distribution Function (CDF)")
    c2.plotly_chart(fig39, use_container_width=True)

    # 40. Segmentasi Siswa (K-Means Clustering)
    st.subheader("40. Segmentasi Siswa dengan K-Means Clustering")
    num_clusters = st.selectbox("Jumlah Klaster Performa", [3, 4, 5])
    
    # Melatih K-Means sederhana dari skor
    X = df[['math_score', 'reading_score', 'writing_score']]
    if not X.empty and len(X) >= num_clusters:
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        df['Cluster'] = kmeans.fit_predict(X)
        df['Cluster'] = df['Cluster'].astype(str) # Ubah ke string untuk warna diskrit
        
        fig40 = px.scatter_3d(df, x='math_score', y='reading_score', z='writing_score', color='Cluster', title="Visualisasi 3D Segmentasi Klaster")
        fig40.update_layout(margin=dict(l=0, r=0, b=0, t=30))
        st.plotly_chart(fig40, use_container_width=True)
    else:
        st.warning("Data tidak cukup untuk melakukan clustering berdasarkan filter saat ini.")

    # 35 & 36. Dataframe & Download
    st.subheader("35. Dataframe Interaktif")
    st.dataframe(df, use_container_width=True)
    
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 36. Download Data Tersaring (CSV)",
        data=csv,
        file_name='filtered_student_performance.csv',
        mime='text/csv',
    )
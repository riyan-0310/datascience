import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.stats import gaussian_kde
import io
import warnings
warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════
st.set_page_config(
    page_title="Segmentasi Mahasiswa | Unsupervised Learning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════
#  GLOBAL THEME
# ═══════════════════════════════════════════════════
PALETTE = ["#00F5FF","#FF6B35","#7B2FBE","#00D68F","#FFD166"]
BG      = "#0A0E1A"
CARD    = "#111827"
CARD2   = "#1A2235"
TEXT    = "#E2E8F0"
ACCENT  = "#00F5FF"
BORDER  = "#2D3748"

CLUSTER_NAMES = {
    0: "C0-Active Learners",
    1: "C1-Consistent Performers",
    2: "C2-High Performers",
    3: "C3-Growth Potential"
}
CLUSTER_COLORS = {
    "C0-Active Learners":       "#00F5FF",
    "C1-Consistent Performers": "#FF6B35",
    "C2-High Performers":       "#7B2FBE",
    "C3-Growth Potential":      "#00D68F"
}
CLUSTER_ICONS = {
    "C0-Active Learners":       "⚡",
    "C1-Consistent Performers": "🎯",
    "C2-High Performers":       "🏆",
    "C3-Growth Potential":      "🌱"
}
CLUSTER_DESC = {
    "C0-Active Learners":       "Mahasiswa dengan partisipasi aktif tinggi, rajin mengikuti diskusi dan aktivitas online meski skor ujian sedang.",
    "C1-Consistent Performers": "Mahasiswa dengan performa stabil dan konsisten di semua aspek akademik.",
    "C2-High Performers":       "Mahasiswa berprestasi tinggi dengan jam belajar dan nilai ujian tertinggi.",
    "C3-Growth Potential":      "Mahasiswa dengan potensi berkembang yang membutuhkan dukungan dan bimbingan lebih."
}
RECOMMENDATIONS = {
    "C0-Active Learners": [
        "📚 Manfaatkan semangat aktif untuk belajar lebih terstruktur",
        "🤝 Bentuk kelompok belajar rutin mingguan",
        "🎯 Ikuti workshop teknik manajemen waktu belajar",
        "📊 Gunakan flashcard dan peta konsep untuk memahami materi",
    ],
    "C1-Consistent Performers": [
        "🚀 Pertahankan konsistensi dan tingkatkan target lebih tinggi",
        "🔬 Ikuti program riset bersama dosen",
        "🏅 Daftarkan diri ke kompetisi akademik kampus",
        "📖 Ambil mata kuliah pilihan yang menantang",
    ],
    "C2-High Performers": [
        "🏆 Ikuti kompetisi nasional dan internasional",
        "🔭 Bergabung dengan laboratorium riset",
        "👨‍🏫 Jadi asisten dosen atau tutor sebaya",
        "📝 Mulai menulis paper/artikel ilmiah",
    ],
    "C3-Growth Potential": [
        "💬 Jadwalkan sesi mentoring rutin dengan dosen pembimbing",
        "📋 Buat jadwal belajar harian yang terstruktur",
        "🎓 Ikuti program tutoring akademik intensif",
        "🧘 Kelola stres dan motivasi dengan konseling kampus",
    ]
}

plt.rcParams.update({
    "figure.facecolor":  BG,   "axes.facecolor":   CARD,
    "axes.edgecolor":    BORDER,"axes.labelcolor":  TEXT,
    "xtick.color":       TEXT,  "ytick.color":      TEXT,
    "text.color":        TEXT,  "grid.color":       "#1E2A3A",
    "grid.alpha":        0.6,   "font.family":      "monospace",
    "axes.spines.top":   False, "axes.spines.right":False,
    "legend.facecolor":  CARD,  "legend.edgecolor": BORDER,
})

# ═══════════════════════════════════════════════════
#  CSS
# ═══════════════════════════════════════════════════
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700;800&display=swap');
html,body,[data-testid="stAppViewContainer"],[data-testid="stApp"]{{
    background-color:{BG}!important;color:{TEXT}!important;
    font-family:'Sora',sans-serif!important;}}
[data-testid="stSidebar"]{{background-color:{CARD}!important;border-right:1px solid {BORDER}!important;}}
[data-testid="stSidebar"] *{{color:{TEXT}!important;font-family:'Sora',sans-serif!important;}}
[data-testid="stHeader"]{{background-color:{BG}!important;}}
[data-testid="stMetric"]{{background:{CARD2}!important;border:1px solid {BORDER}!important;
    border-radius:14px!important;padding:18px 20px!important;transition:all 0.3s;}}
[data-testid="stMetric"]:hover{{border-color:{ACCENT}!important;box-shadow:0 0 20px rgba(0,245,255,.15)!important;}}
[data-testid="stMetricLabel"]{{color:#94A3B8!important;font-family:'Space Mono',monospace!important;
    font-size:.72rem!important;text-transform:uppercase;letter-spacing:.1em;}}
[data-testid="stMetricValue"]{{color:{ACCENT}!important;font-family:'Space Mono',monospace!important;
    font-size:1.85rem!important;font-weight:700!important;}}
[data-testid="stDataFrame"],.stDataFrame{{background:{CARD}!important;border:1px solid {BORDER}!important;border-radius:10px!important;}}
iframe{{background:{CARD}!important;}}
[data-testid="stSelectbox"]>div>div{{background:{CARD2}!important;border:1px solid {BORDER}!important;
    border-radius:8px!important;color:{TEXT}!important;}}
[data-testid="stSelectbox"] label{{color:{ACCENT}!important;font-family:'Space Mono',monospace!important;
    font-size:.78rem!important;text-transform:uppercase;letter-spacing:.08em;}}
[data-testid="stMultiSelect"] label{{color:{ACCENT}!important;font-family:'Space Mono',monospace!important;
    font-size:.78rem!important;text-transform:uppercase;}}
[data-testid="stMultiSelect"]>div>div{{background:{CARD2}!important;border:1px solid {BORDER}!important;border-radius:8px!important;}}
[data-testid="stSlider"] label{{color:{ACCENT}!important;font-family:'Space Mono',monospace!important;
    text-transform:uppercase;font-size:.75rem!important;}}
[data-testid="stTabs"] [data-baseweb="tab-list"]{{background:{CARD}!important;
    border-bottom:1px solid {BORDER}!important;border-radius:10px 10px 0 0!important;padding:4px 8px 0;gap:4px;}}
[data-testid="stTabs"] [data-baseweb="tab"]{{background:transparent!important;color:#64748B!important;
    font-family:'Space Mono',monospace!important;font-size:.78rem!important;text-transform:uppercase;
    letter-spacing:.05em;border-radius:8px 8px 0 0!important;padding:8px 16px!important;
    border:none!important;transition:all 0.2s;}}
[data-testid="stTabs"] [aria-selected="true"]{{background:{CARD2}!important;color:{ACCENT}!important;
    border-bottom:2px solid {ACCENT}!important;}}
[data-testid="stTabs"] [data-baseweb="tab-panel"]{{background:{CARD2}!important;
    border:1px solid {BORDER}!important;border-top:none!important;
    border-radius:0 0 10px 10px!important;padding:24px!important;}}
[data-testid="stNumberInput"] label{{color:{ACCENT}!important;font-family:'Space Mono',monospace!important;
    font-size:.75rem!important;text-transform:uppercase;letter-spacing:.07em;}}
[data-testid="stNumberInput"] input{{background:{CARD2}!important;border:1px solid {BORDER}!important;
    color:{TEXT}!important;border-radius:8px!important;}}
.stButton button{{background:linear-gradient(135deg,#00F5FF22,#7B2FBE22)!important;
    border:1px solid {ACCENT}!important;color:{ACCENT}!important;
    font-family:'Space Mono',monospace!important;font-size:.78rem!important;
    text-transform:uppercase;letter-spacing:.1em;border-radius:8px!important;
    padding:10px 24px!important;transition:all 0.25s;}}
.stButton button:hover{{background:{ACCENT}!important;color:{BG}!important;
    box-shadow:0 0 20px rgba(0,245,255,.3)!important;}}
hr{{border-color:{BORDER}!important;margin:32px 0!important;}}
::-webkit-scrollbar{{width:6px;height:6px;}}
::-webkit-scrollbar-track{{background:{BG};}}
::-webkit-scrollbar-thumb{{background:{BORDER};border-radius:3px;}}
.section-head{{font-family:'Space Mono',monospace;color:{ACCENT};font-size:.75rem;
    text-transform:uppercase;letter-spacing:.14em;margin-bottom:6px;}}
.predict-result{{background:linear-gradient(135deg,{CARD2},#0F2040);border:2px solid {ACCENT};
    border-radius:16px;padding:28px 32px;text-align:center;
    box-shadow:0 0 40px rgba(0,245,255,.15);}}
.rec-card{{background:{CARD};border-left:3px solid {ACCENT};border-radius:0 10px 10px 0;
    padding:12px 18px;margin:8px 0;font-family:'Sora',sans-serif;
    font-size:.92rem;color:{TEXT};transition:all 0.2s;}}
.rec-card:hover{{background:{CARD2};border-left-color:#FF6B35;}}
.health-bar-wrap{{background:#1E2A3A;border-radius:99px;height:12px;width:100%;margin:6px 0 14px;}}
.health-bar{{height:12px;border-radius:99px;transition:width 0.8s ease;}}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════
def plotly_dark(fig, title="", height=420):
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=CARD,
        font=dict(color=TEXT, family="Space Mono, monospace", size=11),
        title=dict(text=title, x=0.5, font=dict(size=14, color=ACCENT, family="Space Mono, monospace")),
        height=height, margin=dict(l=24, r=24, t=52, b=24),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        legend=dict(bgcolor=CARD, bordercolor=BORDER, borderwidth=1, font=dict(color=TEXT, size=11)),
    )
    return fig

# ═══════════════════════════════════════════════════
#  BUILD MODEL — cached so it runs ONCE from data
# ═══════════════════════════════════════════════════
FEAT_COLS = ["StudyHours","Attendance","AssignmentCompletion","OnlineCourses",
             "Discussions","Motivation","StressLevel","LearningStyle",
             "EngagementScore","AcademicIndex","ExamScore"]

@st.cache_resource
def build_model(df_hash):
    """Fit scaler + KMeans on actual data. Cached by data hash."""
    feat_available = [c for c in FEAT_COLS if c in st.session_state._df.columns]
    numeric_df     = st.session_state._df[feat_available].select_dtypes(include=np.number)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric_df)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    km.fit(scaled)
    return scaler, km, list(numeric_df.columns)

# ═══════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════
if "logged_in"  not in st.session_state: st.session_state.logged_in  = False
if "username"   not in st.session_state: st.session_state.username   = ""

# ═══════════════════════════════════════════════════
#  LOGIN
# ═══════════════════════════════════════════════════
if not st.session_state.logged_in:
    st.markdown(f"""
    <div style='text-align:center;padding:50px 0 10px;'>
        <div style='font-size:3.8rem;margin-bottom:10px;'>🎓</div>
        <div style='font-family:"Space Mono",monospace;font-size:1.35rem;
                    color:{ACCENT};letter-spacing:.12em;font-weight:700;'>
            SEGMENTASI MAHASISWA
        </div>
        <div style='font-family:"Space Mono",monospace;font-size:.72rem;
                    color:#64748B;letter-spacing:.14em;margin-top:6px;'>
            UNSUPERVISED LEARNING — K-MEANS CLUSTERING + PCA
        </div>
    </div>""", unsafe_allow_html=True)

    _, col_b, _ = st.columns([1,1.4,1])
    with col_b:
        st.markdown(f"""
        <div style='background:{CARD};border:1px solid {BORDER};border-radius:20px;
                    padding:36px;margin-top:20px;box-shadow:0 8px 60px rgba(0,0,0,.5);'>
            <div style='font-family:"Space Mono",monospace;color:{ACCENT};font-size:.8rem;
                        text-transform:uppercase;letter-spacing:.12em;text-align:center;margin-bottom:20px;'>
                ── Masuk ke Platform ──
            </div>
        </div>""", unsafe_allow_html=True)
        with st.form("login_form"):
            nama = st.text_input("Nama Mahasiswa / Dosen", placeholder="Masukkan nama Anda...")
            if st.form_submit_button("  MASUK", use_container_width=True):
                if nama.strip():
                    st.session_state.logged_in = True
                    st.session_state.username  = nama.strip()
                    st.rerun()
                else:
                    st.error("Harap masukkan nama terlebih dahulu.")
    st.stop()

# ═══════════════════════════════════════════════════
#  LOAD DATA
# ═══════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("student_segmentation_result.csv")
    if "ClusterLabel" not in df.columns and "Cluster" in df.columns:
        df["ClusterLabel"] = df["Cluster"].map(CLUSTER_NAMES)
    return df

try:
    df = load_data()
    st.session_state._df = df          # expose to build_model
except FileNotFoundError:
    st.error("⚠️ `student_segmentation_result.csv` tidak ditemukan. Jalankan notebook terlebih dahulu.")
    st.stop()

# Build model from actual data (cached)
df_hash = len(df)
scaler_model, km_model, model_feat_cols = build_model(df_hash)

# ═══════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center;padding:20px 0 12px;'>
        <div style='font-family:"Space Mono",monospace;font-size:1.3rem;color:{ACCENT};letter-spacing:.12em;'>🎓 SEGMENTASI</div>
        <div style='font-family:"Space Mono",monospace;font-size:.65rem;color:#64748B;letter-spacing:.1em;margin-top:4px;'>STUDENT ANALYTICS PLATFORM</div>
        <hr style='border-color:{BORDER};margin:14px 0 10px;'>
        <div style='font-family:"Space Mono",monospace;font-size:.7rem;color:#94A3B8;'>Selamat datang,</div>
        <div style='font-family:"Space Mono",monospace;font-size:.95rem;color:{ACCENT};font-weight:700;margin-top:4px;'>
            {st.session_state.username}
        </div>
        <hr style='border-color:{BORDER};margin:10px 0 16px;'>
    </div>""", unsafe_allow_html=True)

    st.markdown('<p class="section-head">📌 Navigasi</p>', unsafe_allow_html=True)
    page = st.radio("", [
        "  Dashboard Overview",
        "  Distribusi & EDA",
        "  Analisis Cluster",
        "  Visualisasi PCA",
        "  Data Explorer",
        "  Prediksi & Health Score",
        "  Rekomendasi",
        "  Download Laporan",
    ], label_visibility="collapsed")

    st.markdown(f"<hr style='border-color:{BORDER};margin:18px 0;'>", unsafe_allow_html=True)
    st.markdown('<p class="section-head">⚙️ Filter</p>', unsafe_allow_html=True)
    all_labels = sorted(df["ClusterLabel"].unique())
    selected_clusters = st.multiselect("Filter Cluster", options=all_labels, default=all_labels)

    st.markdown(f"<hr style='border-color:{BORDER};margin:18px 0;'>", unsafe_allow_html=True)
    if st.button("🚪 Keluar", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.username  = ""
        st.rerun()

    st.markdown(f"""
    <div style='font-family:"Space Mono",monospace;font-size:.62rem;
                color:#475569;line-height:1.9;text-align:center;margin-top:12px;'>
        Python · Pandas · Scikit-Learn<br>Plotly · Seaborn · Streamlit<br>K-Means · PCA · Silhouette
    </div>""", unsafe_allow_html=True)

dff = df[df["ClusterLabel"].isin(selected_clusters)]

# ═══════════════════════════════════════════════════
#  BANNER
# ═══════════════════════════════════════════════════
st.markdown(f"""
<div style='background:linear-gradient(135deg,{CARD} 0%,#0F1D35 60%,#1A0A2E 100%);
            border:1px solid {BORDER};border-radius:18px;padding:28px 36px;margin-bottom:26px;
            box-shadow:0 4px 40px rgba(0,245,255,.08);'>
    <div style='display:flex;align-items:center;gap:20px;'>
        <div style='font-size:2.8rem;'>🎓</div>
        <div>
            <div style='font-family:"Sora",sans-serif;font-size:1.4rem;font-weight:800;
                        color:{ACCENT};letter-spacing:.04em;line-height:1.2;'>
                Segmentasi Karakteristik dan Pola Belajar Mahasiswa
            </div>
            <div style='font-family:"Space Mono",monospace;font-size:.72rem;
                        color:#64748B;letter-spacing:.1em;margin-top:6px;'>
                Menggunakan Unsupervised Learning untuk Meningkatkan Performa Akademik
            </div>
        </div>
        <div style='margin-left:auto;text-align:right;'>
            <div style='font-family:"Space Mono",monospace;font-size:.65rem;color:#64748B;'>
                K-MEANS CLUSTERING + PCA
            </div>
        </div>
    </div>
</div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  PAGE: DASHBOARD OVERVIEW
# ════════════════════════════════════════════════════════════
if "Overview" in page:
    total     = len(dff)
    avg_score = dff["ExamScore"].mean() if "ExamScore" in dff.columns else 0
    avg_eng   = dff["EngagementScore"].mean() if "EngagementScore" in dff.columns else 0
    avg_att   = dff["Attendance"].mean() if "Attendance" in dff.columns else 0
    avg_study = dff["StudyHours"].mean() if "StudyHours" in dff.columns else 0

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Total Mahasiswa", f"{total:,}")
    c2.metric("Jumlah Cluster",  f"{dff['Cluster'].nunique()}")
    c3.metric("Rata-rata Nilai", f"{avg_score:.1f}")
    c4.metric("Avg Engagement",  f"{avg_eng:.2f}")
    c5.metric("Avg Kehadiran",   f"{avg_att:.1f}%")
    c6.metric("Avg Jam Belajar", f"{avg_study:.1f} h")

    st.markdown(f"<hr style='border-color:{BORDER};margin:22px 0 18px;'>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<p class="section-head">📌 Distribusi Populasi Cluster</p>', unsafe_allow_html=True)
        counts = dff["ClusterLabel"].value_counts().reset_index()
        counts.columns = ["ClusterLabel","Count"]
        fig_pie = go.Figure(go.Pie(
            labels=counts["ClusterLabel"], values=counts["Count"], hole=0.48,
            marker=dict(colors=PALETTE[:4], line=dict(color=BG,width=2)),
            textfont=dict(size=12,family="Space Mono, monospace"),
            hovertemplate="<b>%{label}</b><br>%{value} mahasiswa (%{percent})<extra></extra>",
        ))
        plotly_dark(fig_pie, "Distribusi Populasi Cluster", 380)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_r:
        st.markdown('<p class="section-head">📈 Rata-rata Nilai Ujian per Cluster</p>', unsafe_allow_html=True)
        avg_by = dff.groupby("ClusterLabel")["ExamScore"].mean().reset_index()
        fig_bar = go.Figure(go.Bar(
            x=avg_by["ClusterLabel"], y=avg_by["ExamScore"],
            marker=dict(color=[CLUSTER_COLORS.get(l,ACCENT) for l in avg_by["ClusterLabel"]],
                        line=dict(color=BG,width=1)),
            text=avg_by["ExamScore"].round(1), textposition="outside",
            textfont=dict(color=TEXT,size=12),
        ))
        plotly_dark(fig_bar, "Rata-rata Nilai Ujian per Cluster", 380)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown(f"<hr style='border-color:{BORDER};margin:8px 0 18px;'>", unsafe_allow_html=True)
    st.markdown('<p class="section-head">🃏 Profil Tiap Cluster</p>', unsafe_allow_html=True)
    profile_cols = [c for c in ["StudyHours","Attendance","ExamScore","EngagementScore","AcademicIndex"] if c in dff.columns]
    summary = dff.groupby("ClusterLabel")[profile_cols].mean().round(2)
    summary["Jumlah"] = dff.groupby("ClusterLabel").size()
    summary["Pct (%)"] = (summary["Jumlah"]/len(dff)*100).round(1)

    for i, lbl in enumerate(sorted(dff["ClusterLabel"].unique())):
        if lbl not in summary.index: continue
        row  = summary.loc[lbl]
        col  = CLUSTER_COLORS.get(lbl,ACCENT)
        icon = CLUSTER_ICONS.get(lbl,"📊")
        if i % 4 == 0:
            cols = st.columns(4)
        with cols[i % 4]:
            st.markdown(f"""
            <div style='background:{CARD2};border:1px solid {col}40;border-top:3px solid {col};
                        border-radius:14px;padding:20px 18px;margin-bottom:12px;
                        box-shadow:0 4px 20px {col}15;'>
                <div style='font-size:1.8rem;text-align:center;margin-bottom:8px;'>{icon}</div>
                <div style='font-family:"Space Mono",monospace;font-size:.72rem;color:{col};
                            text-transform:uppercase;letter-spacing:.08em;text-align:center;margin-bottom:10px;'>{lbl}</div>
                <div style='display:flex;justify-content:space-between;margin:5px 0;'>
                    <span style='font-family:"Space Mono",monospace;font-size:.68rem;color:#64748B;'>MAHASISWA</span>
                    <span style='font-family:"Space Mono",monospace;font-size:.78rem;color:{TEXT};font-weight:700;'>{int(row.get("Jumlah",0))} ({row.get("Pct (%)","−")}%)</span>
                </div>
                <div style='display:flex;justify-content:space-between;margin:5px 0;'>
                    <span style='font-family:"Space Mono",monospace;font-size:.68rem;color:#64748B;'>AVG NILAI</span>
                    <span style='font-family:"Space Mono",monospace;font-size:.78rem;color:{col};font-weight:700;'>{row.get("ExamScore","−")}</span>
                </div>
                <div style='display:flex;justify-content:space-between;margin:5px 0;'>
                    <span style='font-family:"Space Mono",monospace;font-size:.68rem;color:#64748B;'>JAM BELAJAR</span>
                    <span style='font-family:"Space Mono",monospace;font-size:.78rem;color:{TEXT};'>{row.get("StudyHours","−")} h</span>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown(f"<hr style='border-color:{BORDER};margin:22px 0 16px;'>", unsafe_allow_html=True)
    st.markdown('<p class="section-head">🕸️ Radar Profil Cluster</p>', unsafe_allow_html=True)
    radar_features = [c for c in ["StudyHours","Attendance","AssignmentCompletion","Discussions","EngagementScore","ExamScore"] if c in dff.columns]
    cm = dff.groupby("Cluster")[radar_features].mean()
    cn = (cm - cm.min()) / (cm.max() - cm.min() + 1e-9)
    fig_radar = go.Figure()
    for cid in sorted(dff["Cluster"].unique()):
        if cid not in cn.index: continue
        vals = cn.loc[cid].tolist(); vals += vals[:1]
        cats = radar_features + [radar_features[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=cats, fill="toself",
            name=CLUSTER_NAMES.get(cid,f"C{cid}"),
            line=dict(color=PALETTE[cid%len(PALETTE)],width=2.5),
            fillcolor=PALETTE[cid%len(PALETTE)], opacity=0.22
        ))
    fig_radar.update_layout(
        polar=dict(bgcolor=CARD,
            radialaxis=dict(visible=True,range=[0,1],gridcolor=BORDER,color="#64748B",tickfont=dict(size=9)),
            angularaxis=dict(gridcolor=BORDER,color=TEXT,tickfont=dict(size=11,family="Space Mono, monospace"))),
        paper_bgcolor=BG, font=dict(color=TEXT,family="Space Mono, monospace"),
        title=dict(text="Radar Profil — Fitur Ternormalisasi per Cluster",x=0.5,font=dict(size=14,color=ACCENT)),
        legend=dict(bgcolor=CARD,bordercolor=BORDER,borderwidth=1,font=dict(color=TEXT)),
        height=460, margin=dict(l=40,r=40,t=60,b=40)
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ════════════════════════════════════════════════════════════
#  PAGE: EDA
# ════════════════════════════════════════════════════════════
elif "Distribusi" in page:
    st.markdown('<p class="section-head">📊 Analisis Distribusi</p>', unsafe_allow_html=True)
    tab1, tab2, tab3 = st.tabs(["  DISTRIBUSI NUMERIK  ","  KATEGORIKAL  ","  MATRIKS KORELASI  "])

    with tab1:
        num_cols = [c for c in ["StudyHours","Attendance","AssignmentCompletion","OnlineCourses","Discussions","ExamScore"] if c in dff.columns]
        cool_cmap = plt.cm.get_cmap("cool")
        fig, axes = plt.subplots(2, 3, figsize=(18,10))
        fig.patch.set_facecolor(BG)
        fig.suptitle("Distribusi Fitur Numerik", fontsize=14, fontweight="bold", color=ACCENT, y=1.01)
        for ax, col in zip(axes.flat, num_cols):
            ax.set_facecolor(CARD)
            data = dff[col].dropna()
            n, bins, patches = ax.hist(data, bins=25, edgecolor=BG, linewidth=0.5, alpha=0.85)
            bin_centers = 0.5*(bins[:-1]+bins[1:])
            col_vals = (bin_centers-bin_centers.min())/(bin_centers.max()-bin_centers.min()+1e-9)
            for cv, p in zip(col_vals, patches): p.set_facecolor(cool_cmap(cv))
            if len(data) > 1:
                kde = gaussian_kde(data); xr = np.linspace(data.min(),data.max(),200)
                ax2 = ax.twinx(); ax2.plot(xr,kde(xr),color="#FF6B35",lw=2.5)
                ax2.set_yticks([]); ax2.set_facecolor(CARD)
            ax.axvline(data.mean(),color="#FFD166",lw=1.5,linestyle="--",alpha=0.9)
            ax.set_title(col, fontsize=11, fontweight="bold", color=TEXT)
            ax.tick_params(colors=TEXT, labelsize=8)
        plt.tight_layout(); st.pyplot(fig)

    with tab2:
        cat_cols = [c for c in ["LearningStyle","Gender","Motivation","StressLevel","Extracurricular","Internet"] if c in dff.columns]
        fig2, axes2 = plt.subplots(2, 3, figsize=(18,10))
        fig2.patch.set_facecolor(BG)
        fig2.suptitle("Analisis Kategorikal", fontsize=14, fontweight="bold", color=ACCENT, y=1.01)
        for ax, col in zip(axes2.flat, cat_cols):
            ax.set_facecolor(CARD)
            vc = dff[col].value_counts()
            bars = ax.barh(vc.index.astype(str), vc.values, color=PALETTE[:len(vc)], edgecolor=BG, height=0.65)
            for bar, val in zip(bars, vc.values):
                ax.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
                        f" {val:,}", va="center", fontsize=9, color=TEXT, fontweight="bold")
            ax.set_title(col, fontsize=11, fontweight="bold", color=TEXT)
            ax.tick_params(colors=TEXT, labelsize=9); ax.invert_yaxis()
        plt.tight_layout(); st.pyplot(fig2)

    with tab3:
        numeric_df = dff.select_dtypes(include=np.number).drop(
            columns=[c for c in ["Cluster","PCA1","PCA2","PCA3"] if c in dff.columns], errors="ignore")
        corr = numeric_df.corr()
        cmap_div = LinearSegmentedColormap.from_list("custom",["#7B2FBE",BG,"#00F5FF"],N=256)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        fig3, ax3 = plt.subplots(figsize=(14,11))
        fig3.patch.set_facecolor(BG); ax3.set_facecolor(CARD)
        sns.heatmap(corr, mask=mask, cmap=cmap_div, center=0, annot=True, fmt=".2f",
                    annot_kws={"size":9,"color":TEXT}, linewidths=0.5, linecolor="#1E2A3A",
                    cbar_kws={"shrink":0.8}, ax=ax3, vmin=-1, vmax=1)
        ax3.set_title("Matriks Korelasi Fitur", fontsize=15, fontweight="bold", color=ACCENT, pad=15)
        ax3.tick_params(colors=TEXT, labelsize=9)
        plt.xticks(rotation=45, ha="right"); plt.tight_layout(); st.pyplot(fig3)


# ════════════════════════════════════════════════════════════
#  PAGE: CLUSTER ANALYSIS
# ════════════════════════════════════════════════════════════
elif "Cluster" in page:
    st.markdown('<p class="section-head">🤖 Analisis Cluster</p>', unsafe_allow_html=True)
    tab_a, tab_b, tab_c = st.tabs(["  PERBANDINGAN FITUR  ","  BOXPLOT  ","  ELBOW + SILHOUETTE  "])

    with tab_a:
        cf = [c for c in ["ExamScore","StudyHours","Attendance","EngagementScore","AcademicIndex"] if c in dff.columns]
        cs = dff.groupby("ClusterLabel")[cf].mean().reset_index()
        fig_g = go.Figure()
        for c2, color in zip(cf, PALETTE):
            fig_g.add_trace(go.Bar(x=cs["ClusterLabel"], y=cs[c2], name=c2,
                marker_color=color, text=cs[c2].round(2), textposition="outside",
                textfont=dict(size=11,color=TEXT)))
        fig_g.update_layout(barmode="group")
        plotly_dark(fig_g, "Perbandingan Fitur Antar Cluster", 460)
        st.plotly_chart(fig_g, use_container_width=True)

    with tab_b:
        bf = [c for c in ["ExamScore","StudyHours","Attendance","EngagementScore","AcademicIndex"] if c in dff.columns]
        fig_b, axes_b = plt.subplots(1, len(bf), figsize=(20,7))
        fig_b.patch.set_facecolor(BG)
        fig_b.suptitle("Distribusi Fitur per Cluster (Boxplot)", fontsize=14, fontweight="bold", color=ACCENT, y=1.02)
        cids = sorted(dff["Cluster"].unique())
        for ax, feat in zip(axes_b, bf):
            ax.set_facecolor(CARD)
            bp = ax.boxplot([dff[dff["Cluster"]==c][feat].values for c in cids], patch_artist=True,
                            medianprops=dict(color="white",lw=2.5),
                            whiskerprops=dict(color=BORDER), capprops=dict(color=BORDER),
                            flierprops=dict(markerfacecolor=ACCENT,markersize=3,alpha=0.4))
            for patch, color in zip(bp["boxes"], PALETTE):
                patch.set_facecolor(color); patch.set_alpha(0.75)
            ax.set_title(feat, fontsize=10, fontweight="bold", color=TEXT)
            ax.set_xticklabels([f"C{i}" for i in cids], color=TEXT, fontsize=9)
            ax.tick_params(colors=TEXT, labelsize=8); ax.grid(True, axis="y", alpha=0.3)
        plt.tight_layout(); st.pyplot(fig_b)

    with tab_c:
        feat_available = [c for c in FEAT_COLS if c in df.columns]
        numeric_only   = df[feat_available].select_dtypes(include=np.number)
        scaled_all     = StandardScaler().fit_transform(numeric_only)
        with st.spinner("Menghitung Elbow & Silhouette…"):
            wcss, sil = [], []
            for k in range(2,11):
                km2 = KMeans(n_clusters=k, random_state=42, n_init=10)
                lbs = km2.fit_predict(scaled_all)
                wcss.append(km2.inertia_); sil.append(silhouette_score(scaled_all,lbs))
        k_range = list(range(2,11))
        c1e, c2e = st.columns(2)
        with c1e:
            fig_e = go.Figure()
            fig_e.add_trace(go.Scatter(x=k_range, y=wcss, mode="lines+markers",
                line=dict(color=ACCENT,width=2.5), marker=dict(color="#FF6B35",size=9),
                fill="tozeroy", fillcolor="rgba(0,245,255,0.06)", name="WCSS"))
            fig_e.add_vline(x=4, line_color="#FFD166", line_dash="dash", line_width=2,
                            annotation_text="K=4", annotation_font_color="#FFD166")
            plotly_dark(fig_e, "Elbow Method — WCSS", 360)
            st.plotly_chart(fig_e, use_container_width=True)
        with c2e:
            fig_sv = go.Figure(go.Bar(x=k_range, y=sil,
                marker_color=["#FF6B35" if k==4 else ACCENT for k in k_range],
                text=[f"{v:.3f}" for v in sil], textposition="outside",
                textfont=dict(color=TEXT,size=11)))
            fig_sv.add_vline(x=4, line_color="#FFD166", line_dash="dash",
                              annotation_text="K=4", annotation_font_color="#FFD166")
            plotly_dark(fig_sv, "Silhouette Score per K", 360)
            st.plotly_chart(fig_sv, use_container_width=True)


# ════════════════════════════════════════════════════════════
#  PAGE: PCA
# ════════════════════════════════════════════════════════════
elif "PCA" in page:
    st.markdown('<p class="section-head">🔮 Reduksi Dimensi PCA</p>', unsafe_allow_html=True)
    has2 = all(c in dff.columns for c in ["PCA1","PCA2"])
    has3 = "PCA3" in dff.columns
    tab_2d, tab_3d, tab_scree = st.tabs(["  2D CLUSTER MAP  ","  3D INTERAKTIF  ","  SCREE PLOT  "])

    with tab_2d:
        if has2:
            fig_s, ax_s = plt.subplots(figsize=(14,9))
            fig_s.patch.set_facecolor(BG); ax_s.set_facecolor(CARD)
            for cid, color in enumerate(PALETTE[:4]):
                sub = dff[dff["Cluster"]==cid]
                if sub.empty: continue
                ax_s.scatter(sub["PCA1"],sub["PCA2"],c=color,alpha=0.7,s=60,
                             edgecolors="white",linewidths=0.3,label=CLUSTER_NAMES.get(cid,f"C{cid}"))
                cx,cy = sub["PCA1"].mean(),sub["PCA2"].mean()
                ax_s.annotate(f"C{cid}",(cx,cy),fontsize=13,fontweight="bold",color="white",
                              ha="center",va="center",
                              bbox=dict(boxstyle="circle,pad=0.4",fc=color,alpha=0.9,ec="white"))
            ax_s.set_title("Peta Cluster Mahasiswa — PCA 2D",fontsize=14,fontweight="bold",color=ACCENT,pad=14)
            ax_s.set_xlabel("Principal Component 1",fontsize=12,color=TEXT)
            ax_s.set_ylabel("Principal Component 2",fontsize=12,color=TEXT)
            ax_s.legend(fontsize=11,facecolor=CARD,edgecolor=BORDER,labelcolor=TEXT)
            ax_s.grid(True,alpha=0.2); plt.tight_layout(); st.pyplot(fig_s)
        else:
            st.info("Kolom PCA1/PCA2 tidak ditemukan.")

    with tab_3d:
        if has3:
            fig3d = px.scatter_3d(dff, x="PCA1",y="PCA2",z="PCA3",color="ClusterLabel",
                color_discrete_sequence=PALETTE,
                hover_data={c:True for c in ["ExamScore","StudyHours","Attendance"] if c in dff.columns},
                opacity=0.82)
            fig3d.update_layout(paper_bgcolor=BG,font=dict(color=TEXT,family="Space Mono, monospace"),
                title=dict(text="3D Peta Segmentasi Mahasiswa",x=0.5,font=dict(size=15,color=ACCENT)),
                scene=dict(bgcolor=CARD,
                    xaxis=dict(backgroundcolor=CARD,gridcolor=BORDER),
                    yaxis=dict(backgroundcolor=CARD,gridcolor=BORDER),
                    zaxis=dict(backgroundcolor=CARD,gridcolor=BORDER)),
                legend=dict(bgcolor=CARD,bordercolor=BORDER,borderwidth=1,font=dict(color=TEXT)),
                margin=dict(l=0,r=0,b=0,t=50),height=560)
            st.plotly_chart(fig3d, use_container_width=True)
        else:
            st.info("Kolom PCA3 tidak ditemukan.")

    with tab_scree:
        feat_available = [c for c in FEAT_COLS if c in df.columns]
        ndf = df[feat_available].select_dtypes(include=np.number)
        pca_full = PCA(random_state=42); pca_full.fit(StandardScaler().fit_transform(ndf))
        cum_var = np.cumsum(pca_full.explained_variance_ratio_)
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Bar(x=list(range(1,len(cum_var)+1)),
            y=pca_full.explained_variance_ratio_*100, marker_color=ACCENT, opacity=0.7, name="Individual"))
        fig_sc.add_trace(go.Scatter(x=list(range(1,len(cum_var)+1)), y=cum_var*100, mode="lines+markers",
            line=dict(color="#FF6B35",width=2.5), marker=dict(size=7), name="Kumulatif"))
        fig_sc.add_hline(y=90,line_color="#FFD166",line_dash="dot",
                         annotation_text="Threshold 90%",annotation_font_color="#FFD166")
        plotly_dark(fig_sc,"PCA Scree Plot",420)
        st.plotly_chart(fig_sc, use_container_width=True)


# ════════════════════════════════════════════════════════════
#  PAGE: DATA EXPLORER
# ════════════════════════════════════════════════════════════
elif "Explorer" in page:
    st.markdown('<p class="section-head">🔍 Eksplorasi Data Interaktif</p>', unsafe_allow_html=True)
    col_sel, col_filt = st.columns([2,1])
    with col_filt:
        sel_lbl = st.selectbox("Filter Cluster", ["Semua"]+all_labels)
    exdf = dff if sel_lbl=="Semua" else dff[dff["ClusterLabel"]==sel_lbl]
    with col_sel:
        st.markdown(f"""
        <div style='background:{CARD2};border:1px solid {BORDER};border-radius:10px;padding:14px 18px;margin-bottom:4px;'>
            <span style='font-family:"Space Mono",monospace;color:{ACCENT};font-size:.75rem;'>MENAMPILKAN</span>
            <span style='font-family:"Space Mono",monospace;color:{TEXT};font-size:1.05rem;font-weight:700;margin-left:10px;'>{len(exdf):,} mahasiswa</span>
            <span style='font-family:"Space Mono",monospace;color:#64748B;font-size:.75rem;margin-left:6px;'>/ {len(df):,} total</span>
        </div>""", unsafe_allow_html=True)
    st.dataframe(exdf.reset_index(drop=True), use_container_width=True, height=340)
    st.markdown(f"<hr style='border-color:{BORDER};margin:20px 0 16px;'>", unsafe_allow_html=True)
    st.markdown('<p class="section-head">📈 Scatter Explorer Kustom</p>', unsafe_allow_html=True)
    num_av = [c for c in exdf.select_dtypes(include=np.number).columns if c not in ["Cluster","PCA1","PCA2","PCA3"]]
    sc1,sc2,sc3 = st.columns(3)
    xa = sc1.selectbox("Sumbu X", num_av, index=0)
    ya = sc2.selectbox("Sumbu Y", num_av, index=min(2,len(num_av)-1))
    sz = sc3.selectbox("Ukuran",  ["(tidak ada)"]+num_av, index=0)
    fig_sc2 = px.scatter(exdf, x=xa, y=ya, color="ClusterLabel",
        color_discrete_sequence=PALETTE,
        size=sz if sz!="(tidak ada)" else None, size_max=20,
        hover_data={"ClusterLabel":True}, opacity=0.78)
    plotly_dark(fig_sc2, f"{xa}  ×  {ya}", 460)
    st.plotly_chart(fig_sc2, use_container_width=True)
    st.markdown(f"<hr style='border-color:{BORDER};margin:20px 0 16px;'>", unsafe_allow_html=True)
    st.markdown('<p class="section-head">📋 Statistik Deskriptif</p>', unsafe_allow_html=True)
    st.dataframe(exdf[num_av].describe().round(3).style.background_gradient(cmap="Blues"),
                 use_container_width=True, height=290)


# ════════════════════════════════════════════════════════════
#  PAGE: PREDIKSI + HEALTH SCORE + SEMESTER SIMULATION
# ════════════════════════════════════════════════════════════
elif "Prediksi" in page:

    # ── Fungsi bantu ────────────────────────────────────────
    def compute_health(study, attend, assign, discuss, motivation, stress, exam):
        """Return Academic Score, Learning Health, Productivity Index (0-100)."""
        # Academic Score: bobot nilai, kehadiran, tugas
        academic = (exam * 0.50 + attend * 0.30 + assign * 0.20)
        academic = min(100, max(0, academic))

        # Learning Health: semangat belajar vs stres
        stress_norm = (stress / 10) * 100          # stress 1-10 → 10-100
        motivation_norm = (motivation / 10) * 100
        learning = (motivation_norm * 0.6 + (100 - stress_norm) * 0.4)
        learning = min(100, max(0, learning))

        # Productivity Index: jam belajar + diskusi + engagement
        study_norm = min(study / 12 * 100, 100)
        discuss_norm = min(discuss, 100)
        productivity = (study_norm * 0.4 + discuss_norm * 0.35 + assign * 0.25)
        productivity = min(100, max(0, productivity))

        return round(academic,1), round(learning,1), round(productivity,1)

    def health_label(score):
        if score >= 80: return "🟢 Excellent", "#00D68F"
        if score >= 65: return "🟡 Good",      "#FFD166"
        if score >= 50: return "🟠 Stable",    "#FF6B35"
        return "🔴 Needs Attention", "#FF4757"

    def health_bar(score, color):
        return f"""
        <div class='health-bar-wrap'>
            <div class='health-bar' style='width:{score}%;background:{color};'></div>
        </div>"""

    # ── Predict cluster dengan nearest-centroid dari data nyata ─
    def predict_from_data(user_vals_dict):
        """
        Bandingkan input user dengan centroid nyata dari data.
        Pakai nearest centroid berbasis fitur yang DINORMALISASI terhadap rentang data.
        Ini konsisten dengan model yang dilatih di notebook.
        """
        feat_available = [c for c in model_feat_cols if c in user_vals_dict]
        if not feat_available:
            return 0, 0.0, {}

        # Centroid dari data asli (skala asli)
        centroid_real = df.groupby("Cluster")[feat_available].mean()

        # Rentang data untuk normalisasi
        mins = df[feat_available].min()
        maxs = df[feat_available].max()
        rng  = (maxs - mins).replace(0, 1)

        # Normalisasi input user
        user_vec = np.array([(user_vals_dict.get(f,0) - mins[f]) / rng[f] for f in feat_available])

        # Normalisasi centroid
        centroid_norm = (centroid_real[feat_available] - mins[feat_available]) / rng[feat_available]

        # Hitung jarak Euclidean ke tiap centroid
        distances = {}
        for cid in centroid_norm.index:
            c_vec = centroid_norm.loc[cid].values
            distances[cid] = np.sqrt(np.sum((user_vec - c_vec)**2))

        pred_cluster = min(distances, key=distances.get)
        total_dist   = sum(distances.values())
        conf = (1 - distances[pred_cluster] / (total_dist + 1e-9)) / (1 - 1/len(distances)) * 100
        conf = min(99.9, max(50.0, conf))
        return int(pred_cluster), round(conf, 1), distances

    # ── Tabs ─────────────────────────────────────────────────
    tab_pred, tab_health, tab_sim = st.tabs([
        "  🎯 PREDIKSI CLUSTER  ",
        "  💊 ACADEMIC HEALTH SCORE  ",
        "  📈 SIMULASI SEMESTER  "
    ])

    # ── INPUT BERSAMA (kiri sidebar tab) ─────────────────────
    with tab_pred:
        st.markdown(f"""
        <div style='background:{CARD2};border:1px solid {BORDER};border-radius:14px;
                    padding:16px 22px;margin-bottom:22px;'>
            <div style='font-family:"Sora",sans-serif;font-size:.9rem;color:#94A3B8;line-height:1.7;'>
                Masukkan data karakteristik mahasiswa — sistem memprediksi cluster berdasarkan
                <b style='color:{ACCENT};'>centroid nyata dari data</b>, bukan model acak.
                Input rendah semua → akan masuk C3-Growth Potential, bukan High Performers.
            </div>
        </div>""", unsafe_allow_html=True)

        col_in1, col_in2 = st.columns(2)
        ui = {}
        input_def = [
            ("StudyHours",           "Jam Belajar per Hari",     0.0, 24.0,  6.0, 0.5),
            ("Attendance",           "Kehadiran (%)",            0.0, 100.0, 75.0,1.0),
            ("AssignmentCompletion", "Penyelesaian Tugas (%)",   0.0, 100.0, 80.0,1.0),
            ("OnlineCourses",        "Kursus Online (jumlah)",   0.0, 20.0,  3.0, 1.0),
            ("Discussions",          "Diskusi (skor)",           0.0, 100.0, 50.0,1.0),
            ("Motivation",           "Motivasi (1-10)",          1.0, 10.0,  6.0, 0.5),
            ("StressLevel",          "Tingkat Stres (1-10)",     1.0, 10.0,  5.0, 0.5),
            ("EngagementScore",      "Skor Engagement",          0.0, 100.0, 65.0,1.0),
            ("AcademicIndex",        "Indeks Akademik (0-4)",    0.0, 4.0,   2.8, 0.1),
            ("ExamScore",            "Nilai Ujian",              0.0, 100.0, 70.0,1.0),
        ]
        available_inputs = [x for x in input_def if x[0] in df.columns or x[0] in ["Motivation","StressLevel","EngagementScore","AcademicIndex"]]
        half = len(available_inputs) // 2
        for i, (feat, lbl, mn, mx, dflt, step) in enumerate(available_inputs):
            col = col_in1 if i < half else col_in2
            with col:
                ui[feat] = st.slider(lbl, min_value=mn, max_value=mx, value=dflt, step=step)

        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🚀  PREDIKSI CLUSTER SEKARANG", use_container_width=True)

        if predict_btn:
            pred_cluster, conf, distances = predict_from_data(ui)
            pred_label = CLUSTER_NAMES.get(pred_cluster, f"Cluster {pred_cluster}")
            pred_color = CLUSTER_COLORS.get(pred_label, ACCENT)
            pred_icon  = CLUSTER_ICONS.get(pred_label, "📊")
            pred_desc  = CLUSTER_DESC.get(pred_label, "")

            st.markdown(f"""
            <div class='predict-result' style='border-color:{pred_color};margin-top:16px;'>
                <div style='font-size:3.5rem;margin-bottom:10px;'>{pred_icon}</div>
                <div style='font-family:"Space Mono",monospace;font-size:.75rem;
                            color:#94A3B8;letter-spacing:.14em;margin-bottom:6px;'>
                    MAHASISWA INI TERMASUK DALAM
                </div>
                <div style='font-family:"Sora",sans-serif;font-size:2rem;font-weight:800;
                            color:{pred_color};margin-bottom:10px;'>{pred_label}</div>
                <div style='font-family:"Sora",sans-serif;font-size:.9rem;color:#94A3B8;
                            max-width:480px;margin:0 auto 16px;line-height:1.6;'>{pred_desc}</div>
                <div style='font-family:"Space Mono",monospace;font-size:.78rem;color:{pred_color};'>
                    CONFIDENCE: {conf:.1f}%
                </div>
            </div>""", unsafe_allow_html=True)

            # Jarak ke semua cluster
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<p class="section-head">📏 Jarak ke Semua Centroid Cluster</p>', unsafe_allow_html=True)
            dist_cols = st.columns(4)
            for i, (cid, dist) in enumerate(sorted(distances.items())):
                lbl2  = CLUSTER_NAMES.get(cid,f"C{cid}")
                col2  = CLUSTER_COLORS.get(lbl2, ACCENT)
                is_pred = cid == pred_cluster
                with dist_cols[i]:
                    st.markdown(f"""
                    <div style='background:{CARD2};border:{"2px solid "+col2 if is_pred else "1px solid "+BORDER};
                                border-radius:12px;padding:16px;text-align:center;
                                {"box-shadow:0 0 20px "+col2+"40;" if is_pred else ""}'>
                        <div style='font-size:1.4rem;'>{CLUSTER_ICONS.get(lbl2,"📊")}</div>
                        <div style='font-family:"Space Mono",monospace;font-size:.65rem;color:{col2};
                                    text-transform:uppercase;margin:4px 0;'>{lbl2[:20]}</div>
                        <div style='font-family:"Space Mono",monospace;font-size:1rem;color:{TEXT};font-weight:700;'>
                            {dist:.3f}
                        </div>
                        <div style='font-family:"Space Mono",monospace;font-size:.6rem;color:#64748B;'>jarak</div>
                        {"<div style='font-family:Space Mono,monospace;font-size:.6rem;color:"+col2+";margin-top:4px;'>✓ DIPILIH</div>" if is_pred else ""}
                    </div>""", unsafe_allow_html=True)

            st.markdown(f"<hr style='border-color:{BORDER};margin:24px 0 16px;'>", unsafe_allow_html=True)
            st.markdown('<p class="section-head">💡 Rekomendasi untuk Mahasiswa Ini</p>', unsafe_allow_html=True)
            for r in RECOMMENDATIONS.get(pred_label, []):
                st.markdown(f"<div class='rec-card'>{r}</div>", unsafe_allow_html=True)

            # Radar
            st.markdown(f"<hr style='border-color:{BORDER};margin:24px 0 16px;'>", unsafe_allow_html=True)
            st.markdown('<p class="section-head">📡 Posisi Mahasiswa vs Centroid Cluster</p>', unsafe_allow_html=True)
            rf = [f for f in ["StudyHours","Attendance","AssignmentCompletion","EngagementScore","ExamScore"] if f in ui]
            means_all = df.groupby("Cluster")[[f for f in rf if f in df.columns]].mean()
            mn2 = means_all.min(); mx2 = means_all.max()
            mn_norm = (means_all - mn2) / (mx2 - mn2 + 1e-9)
            fig_r = go.Figure()
            for cid in sorted(df["Cluster"].unique()):
                if cid not in mn_norm.index: continue
                vals = mn_norm.loc[cid].tolist(); vals += vals[:1]
                cats = rf + [rf[0]]
                fig_r.add_trace(go.Scatterpolar(r=vals, theta=cats, fill="toself",
                    name=CLUSTER_NAMES.get(cid,f"C{cid}"),
                    line=dict(color=PALETTE[cid%len(PALETTE)],width=1.5,dash="dot"),
                    fillcolor=PALETTE[cid%len(PALETTE)], opacity=0.12))
            u_raw  = np.array([ui.get(f,0) for f in rf])
            u_mn   = np.array([df[f].min() for f in rf if f in df.columns])
            u_mx   = np.array([df[f].max() for f in rf if f in df.columns])
            u_norm = (u_raw - u_mn) / (u_mx - u_mn + 1e-9)
            u_list = u_norm.tolist(); u_list += u_list[:1]
            fig_r.add_trace(go.Scatterpolar(r=u_list, theta=cats, fill="toself",
                name="Input Mahasiswa",
                line=dict(color="#FFD166",width=3), fillcolor="rgba(255, 209, 102, 0.2)"))
            fig_r.update_layout(
                polar=dict(bgcolor=CARD,
                    radialaxis=dict(visible=True,range=[0,1],gridcolor=BORDER,color="#64748B"),
                    angularaxis=dict(gridcolor=BORDER,color=TEXT,tickfont=dict(size=10))),
                paper_bgcolor=BG, font=dict(color=TEXT,family="Space Mono, monospace"),
                title=dict(text="Profil Mahasiswa vs Cluster",x=0.5,font=dict(size=13,color=ACCENT)),
                legend=dict(bgcolor=CARD,bordercolor=BORDER,borderwidth=1,font=dict(color=TEXT)),
                height=440, margin=dict(l=40,r=40,t=60,b=40))
            st.plotly_chart(fig_r, use_container_width=True)

    # ════════════════════════════════════════════════════
    #  TAB: ACADEMIC HEALTH SCORE
    # ════════════════════════════════════════════════════
    with tab_health:
        st.markdown(f"""
        <div style='background:{CARD2};border:1px solid {BORDER};border-radius:14px;
                    padding:16px 22px;margin-bottom:22px;'>
            <div style='font-family:"Sora",sans-serif;font-size:.9rem;color:#94A3B8;line-height:1.7;'>
                <b style='color:{ACCENT};'>Academic Health Score</b> menganalisis tiga dimensi
                kesehatan akademik mahasiswa: performa nilai, kesehatan belajar, dan produktivitas.
                Isi slider di tab Prediksi, lalu tekan tombol di bawah.
            </div>
        </div>""", unsafe_allow_html=True)

        calc_health = st.button("💊  HITUNG HEALTH SCORE SAYA", use_container_width=True, key="btn_health")

        if calc_health:
            study_v    = ui.get("StudyHours", 6)
            attend_v   = ui.get("Attendance", 75)
            assign_v   = ui.get("AssignmentCompletion", 80)
            discuss_v  = ui.get("Discussions", 50)
            motiv_v    = ui.get("Motivation", 6)
            stress_v   = ui.get("StressLevel", 5)
            exam_v     = ui.get("ExamScore", 70)

            acad, learn, prod = compute_health(study_v, attend_v, assign_v, discuss_v, motiv_v, stress_v, exam_v)
            overall = round(acad*0.40 + learn*0.30 + prod*0.30, 1)

            lbl_a, col_a = health_label(acad)
            lbl_l, col_l = health_label(learn)
            lbl_p, col_p = health_label(prod)
            lbl_o, col_o = health_label(overall)

            # Overall banner
            st.markdown(f"""
            <div style='background:linear-gradient(135deg,{CARD2},#0F2040);
                        border:2px solid {col_o};border-radius:18px;padding:28px 32px;
                        text-align:center;margin-bottom:24px;
                        box-shadow:0 0 40px {col_o}25;'>
                <div style='font-size:2.8rem;margin-bottom:8px;'>💊</div>
                <div style='font-family:"Space Mono",monospace;font-size:.75rem;
                            color:#94A3B8;letter-spacing:.14em;margin-bottom:4px;'>
                    OVERALL ACADEMIC HEALTH
                </div>
                <div style='font-family:"Space Mono",monospace;font-size:3rem;
                            color:{col_o};font-weight:700;line-height:1;'>{overall}</div>
                <div style='font-family:"Space Mono",monospace;font-size:.8rem;
                            color:#64748B;margin:2px 0 10px;'>/ 100</div>
                <div style='font-family:"Sora",sans-serif;font-size:1.1rem;
                            color:{col_o};font-weight:700;'>{lbl_o}</div>
            </div>""", unsafe_allow_html=True)

            # Three score cards
            h1, h2, h3 = st.columns(3)
            scores = [
                ("🎓", "Academic Score",      acad,  col_a, lbl_a,
                 "Gabungan nilai ujian, kehadiran, dan penyelesaian tugas."),
                ("🧠", "Learning Health",     learn, col_l, lbl_l,
                 "Keseimbangan antara motivasi belajar dan tingkat stres."),
                ("⚡", "Productivity Index",  prod,  col_p, lbl_p,
                 "Efektivitas jam belajar, diskusi, dan penyelesaian tugas."),
            ]
            for hcol, (icon, title, score, color, label, desc) in zip([h1,h2,h3], scores):
                with hcol:
                    st.markdown(f"""
                    <div style='background:{CARD2};border:1px solid {color}50;border-top:3px solid {color};
                                border-radius:14px;padding:22px 20px;text-align:center;height:100%;'>
                        <div style='font-size:2rem;margin-bottom:8px;'>{icon}</div>
                        <div style='font-family:"Space Mono",monospace;font-size:.7rem;
                                    color:{color};text-transform:uppercase;letter-spacing:.08em;
                                    margin-bottom:8px;'>{title}</div>
                        <div style='font-family:"Space Mono",monospace;font-size:2.2rem;
                                    color:{color};font-weight:700;'>{score}</div>
                        <div style='font-family:"Space Mono",monospace;font-size:.68rem;
                                    color:#64748B;margin-bottom:10px;'>/ 100</div>
                        {health_bar(score, color)}
                        <div style='font-family:"Sora",sans-serif;font-size:.8rem;
                                    color:{color};font-weight:700;margin-bottom:8px;'>{label}</div>
                        <div style='font-family:"Sora",sans-serif;font-size:.78rem;
                                    color:#94A3B8;line-height:1.5;'>{desc}</div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Gauge chart
            st.markdown('<p class="section-head">📊 Visualisasi Health Score</p>', unsafe_allow_html=True)
            fig_gauge = make_subplots(rows=1, cols=3,
                specs=[[{"type":"indicator"},{"type":"indicator"},{"type":"indicator"}]])
            for col_idx, (title, score, color) in enumerate([
                    ("Academic Score", acad, col_a),
                    ("Learning Health", learn, col_l),
                    ("Productivity Index", prod, col_p)], start=1):
                fig_gauge.add_trace(go.Indicator(
                    mode="gauge+number",
                    value=score,
                    title={"text": title, "font": {"size":13, "color": color, "family":"Space Mono, monospace"}},
                    gauge={"axis":{"range":[0,100],"tickcolor":TEXT},
                           "bar":{"color":color,"thickness":0.25},
                           "bgcolor":CARD,"bordercolor":BORDER,
                           "steps":[{"range":[0,50],"color":"#1E2A3A"},
                                    {"range":[50,65],"color":"#1A2030"},
                                    {"range":[65,80],"color":"#162030"},
                                    {"range":[80,100],"color":"#0A1A28"}],
                           "threshold":{"line":{"color":"white","width":2},"value":score}},
                    number={"font":{"color":color,"size":28,"family":"Space Mono, monospace"}},
                ), row=1, col=col_idx)
            fig_gauge.update_layout(
                paper_bgcolor=BG, font=dict(color=TEXT,family="Space Mono, monospace"),
                height=280, margin=dict(l=20,r=20,t=40,b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Diagnosa & saran
            st.markdown(f"<hr style='border-color:{BORDER};margin:20px 0 16px;'>", unsafe_allow_html=True)
            st.markdown('<p class="section-head">📋 Diagnosa & Saran Peningkatan</p>', unsafe_allow_html=True)
            suggestions = []
            if acad  < 65: suggestions.append(("🎓", "Academic Score rendah",   "Tingkatkan kehadiran dan nilai ujian. Buat jadwal belajar lebih intensif."))
            if learn < 65: suggestions.append(("🧠", "Learning Health kurang",   "Kurangi stres dengan teknik manajemen waktu dan konseling kampus."))
            if prod  < 65: suggestions.append(("⚡", "Produktivitas perlu naik", "Tambah jam belajar harian dan aktif berdiskusi dengan teman."))
            if overall >= 80:
                suggestions.append(("🏆", "Status Excellent!", "Pertahankan dan tingkatkan — kamu sudah di jalur terbaik!"))
            for icon, title, saran in suggestions:
                st.markdown(f"""
                <div class='rec-card' style='border-left-color:#FFD166;'>
                    <b>{icon} {title}</b><br>
                    <span style='color:#94A3B8;font-size:.88rem;'>{saran}</span>
                </div>""", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════
    #  TAB: SIMULASI SEMESTER
    # ════════════════════════════════════════════════════
    with tab_sim:
        st.markdown(f"""
        <div style='background:{CARD2};border:1px solid {BORDER};border-radius:14px;
                    padding:16px 22px;margin-bottom:22px;'>
            <div style='font-family:"Sora",sans-serif;font-size:.9rem;color:#94A3B8;line-height:1.7;'>
                <b style='color:{ACCENT};'>Semester Performance Simulation</b> — simulasikan
                "Kalau saya naikkan kehadiran 10%, kira-kira nilai ujian bisa naik berapa?"
                Sistem menghitung estimasi berdasarkan korelasi data nyata.
            </div>
        </div>""", unsafe_allow_html=True)

        # Hitung koefisien korelasi dari data nyata
        sim_features = [c for c in ["StudyHours","Attendance","AssignmentCompletion","Discussions","EngagementScore"] if c in df.columns]
        corr_with_exam = df[sim_features + ["ExamScore"]].corr()["ExamScore"].drop("ExamScore")

        st.markdown('<p class="section-head">⚙️ Sesuaikan Perubahan Semester Depan</p>', unsafe_allow_html=True)
        sim1, sim2 = st.columns(2)

        with sim1:
            delta_study  = st.slider("📚 Perubahan Jam Belajar (jam/hari)", -6.0, 10.0, 0.0, 0.5)
            delta_attend = st.slider("🏫 Perubahan Kehadiran (%)",           -20.0, 20.0, 0.0, 1.0)
            delta_assign = st.slider("📝 Perubahan Penyelesaian Tugas (%)",  -20.0, 20.0, 0.0, 1.0)

        with sim2:
            delta_discuss = st.slider("💬 Perubahan Skor Diskusi",            -20.0, 20.0, 0.0, 1.0)
            delta_motiv   = st.slider("🔥 Perubahan Motivasi (1-10)",         -5.0,  5.0,  0.0, 0.5)
            delta_stress  = st.slider("😰 Perubahan Tingkat Stres (1-10)",    -5.0,  5.0,  0.0, 0.5)

        sim_btn = st.button("📈  JALANKAN SIMULASI", use_container_width=True, key="btn_sim")

        if sim_btn:
            base_study   = ui.get("StudyHours", 6)
            base_attend  = ui.get("Attendance", 75)
            base_assign  = ui.get("AssignmentCompletion", 80)
            base_discuss = ui.get("Discussions", 50)
            base_motiv   = ui.get("Motivation", 6)
            base_stress  = ui.get("StressLevel", 5)
            base_exam    = ui.get("ExamScore", 70)
            base_engage  = ui.get("EngagementScore", 65)

            new_study    = np.clip(base_study   + delta_study,  0, 24)
            new_attend   = np.clip(base_attend  + delta_attend, 0, 100)
            new_assign   = np.clip(base_assign  + delta_assign, 0, 100)
            new_discuss  = np.clip(base_discuss + delta_discuss,0, 100)
            new_motiv    = np.clip(base_motiv   + delta_motiv,  1, 10)
            new_stress   = np.clip(base_stress  + delta_stress, 1, 10)
            new_engage   = np.clip((new_assign + new_discuss) / 2, 0, 100)

            # Estimasi perubahan ExamScore berdasarkan korelasi & delta
            deltas = {
                "StudyHours":           delta_study,
                "Attendance":           delta_attend,
                "AssignmentCompletion": delta_assign,
                "Discussions":          delta_discuss,
                "EngagementScore":      (new_engage - base_engage),
            }
            # Standarisasi delta relatif terhadap std data nyata
            exam_delta = 0
            for feat, d in deltas.items():
                if feat in corr_with_exam.index and feat in df.columns:
                    feat_std = df[feat].std()
                    exam_std = df["ExamScore"].std() if "ExamScore" in df.columns else 10
                    contribution = corr_with_exam[feat] * (d / (feat_std + 1e-9)) * exam_std * 0.5
                    exam_delta += contribution

            # Pengaruh motivasi & stres (tidak langsung)
            motiv_effect = (delta_motiv / 10) * 3.0
            stress_effect = (-delta_stress / 10) * 2.5
            exam_delta += motiv_effect + stress_effect

            new_exam = np.clip(base_exam + exam_delta, 0, 100)

            acad_b, learn_b, prod_b = compute_health(base_study,  base_attend, base_assign, base_discuss, base_motiv, base_stress, base_exam)
            acad_n, learn_n, prod_n = compute_health(new_study,  new_attend,  new_assign,  new_discuss,  new_motiv,  new_stress,  new_exam)
            overall_b = acad_b*0.4 + learn_b*0.3 + prod_b*0.3
            overall_n = acad_n*0.4 + learn_n*0.3 + prod_n*0.3

            # Prediksi cluster baru
            new_ui = dict(ui)
            new_ui.update({
                "StudyHours": new_study, "Attendance": new_attend,
                "AssignmentCompletion": new_assign, "Discussions": new_discuss,
                "Motivation": new_motiv, "StressLevel": new_stress,
                "ExamScore": round(new_exam,1), "EngagementScore": new_engage
            })
            new_cluster, new_conf, _ = predict_from_data(new_ui)
            new_label = CLUSTER_NAMES.get(new_cluster, f"C{new_cluster}")
            old_label = predict_from_data(ui)[0]
            old_label = CLUSTER_NAMES.get(old_label, f"C{old_label}")

            # Pre-compute conditional HTML — jangan taruh ternary di dalam f-string HTML
            old_cluster_id = predict_from_data(ui)[0]
            naik_html = (
                "<div style='font-family:Space Mono,monospace;font-size:.7rem;"
                "color:#00D68F;margin-top:4px;'>↑ NAIK CLUSTER!</div>"
                if new_cluster > old_cluster_id else ""
            )

            # Banner hasil
            exam_change = new_exam - base_exam
            exam_sign   = "+" if exam_change >= 0 else ""
            exam_color  = "#00D68F" if exam_change >= 0 else "#FF4757"
            overall_change = overall_n - overall_b
            ov_sign = "+" if overall_change >= 0 else ""
            ov_color = "#00D68F" if overall_change >= 0 else "#FF4757"

            st.markdown(f"""
            <div style='background:linear-gradient(135deg,{CARD2},#0F2040);
                        border:2px solid {ACCENT};border-radius:16px;padding:24px 28px;
                        margin:16px 0;text-align:center;box-shadow:0 0 30px rgba(0,245,255,.12);'>
                <div style='font-family:"Space Mono",monospace;font-size:.75rem;
                            color:#94A3B8;letter-spacing:.14em;margin-bottom:12px;'>
                    ── HASIL SIMULASI SEMESTER DEPAN ──
                </div>
                <div style='display:flex;justify-content:center;gap:48px;flex-wrap:wrap;'>
                    <div>
                        <div style='font-family:"Space Mono",monospace;font-size:.65rem;color:#64748B;'>ESTIMASI NILAI UJIAN</div>
                        <div style='font-family:"Space Mono",monospace;font-size:2.4rem;color:{exam_color};font-weight:700;'>{new_exam:.1f}</div>
                        <div style='font-family:"Space Mono",monospace;font-size:.8rem;color:{exam_color};'>{exam_sign}{exam_change:.1f} poin</div>
                    </div>
                    <div>
                        <div style='font-family:"Space Mono",monospace;font-size:.65rem;color:#64748B;'>OVERALL HEALTH</div>
                        <div style='font-family:"Space Mono",monospace;font-size:2.4rem;color:{ov_color};font-weight:700;'>{overall_n:.1f}</div>
                        <div style='font-family:"Space Mono",monospace;font-size:.8rem;color:{ov_color};'>{ov_sign}{overall_change:.1f}</div>
                    </div>
                    <div>
                        <div style='font-family:"Space Mono",monospace;font-size:.65rem;color:#64748B;'>CLUSTER PREDIKSI</div>
                        <div style='font-family:"Space Mono",monospace;font-size:1.1rem;color:{CLUSTER_COLORS.get(new_label,ACCENT)};font-weight:700;margin-top:8px;'>
                            {CLUSTER_ICONS.get(new_label,"📊")} {new_label}
                        </div>
                        {naik_html}
                    
            </div>""", unsafe_allow_html=True)

            # Before vs After comparison
            st.markdown(f"<hr style='border-color:{BORDER};margin:20px 0 16px;'>", unsafe_allow_html=True)
            st.markdown('<p class="section-head">📊 Perbandingan Sebelum vs Sesudah</p>', unsafe_allow_html=True)
            metrics_before = [base_study, base_attend, base_assign, base_discuss, base_exam]
            metrics_after  = [new_study,  new_attend,  new_assign,  new_discuss,  new_exam]
            metric_labels  = ["Jam Belajar","Kehadiran (%)","Penyelesaian Tugas","Diskusi","Nilai Ujian"]

            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(name="Sebelum", x=metric_labels, y=metrics_before,
                marker_color="#475569", text=[f"{v:.1f}" for v in metrics_before],
                textposition="outside", textfont=dict(color=TEXT,size=11)))
            fig_cmp.add_trace(go.Bar(name="Sesudah", x=metric_labels, y=metrics_after,
                marker_color=ACCENT, text=[f"{v:.1f}" for v in metrics_after],
                textposition="outside", textfont=dict(color=TEXT,size=11)))
            fig_cmp.update_layout(barmode="group")
            plotly_dark(fig_cmp, "Perbandingan Metrik Akademik — Sebelum vs Sesudah Simulasi", 380)
            st.plotly_chart(fig_cmp, use_container_width=True)

            # Health score comparison
            h_labels = ["Academic Score","Learning Health","Productivity Index","Overall Health"]
            h_before = [acad_b, learn_b, prod_b, overall_b]
            h_after  = [acad_n, learn_n, prod_n, overall_n]
            fig_h = go.Figure()
            fig_h.add_trace(go.Bar(name="Sebelum", x=h_labels, y=h_before,
                marker_color="#7B2FBE", text=[f"{v:.1f}" for v in h_before],
                textposition="outside", textfont=dict(color=TEXT,size=11)))
            fig_h.add_trace(go.Bar(name="Sesudah", x=h_labels, y=h_after,
                marker_color="#00D68F", text=[f"{v:.1f}" for v in h_after],
                textposition="outside", textfont=dict(color=TEXT,size=11)))
            fig_h.update_layout(barmode="group")
            plotly_dark(fig_h, "Health Score — Sebelum vs Sesudah", 340)
            st.plotly_chart(fig_h, use_container_width=True)

            # Kontribusi terbesar
            st.markdown(f"<hr style='border-color:{BORDER};margin:16px 0 12px;'>", unsafe_allow_html=True)
            st.markdown('<p class="section-head">🔍 Faktor Paling Berpengaruh</p>', unsafe_allow_html=True)
            contrib = {}
            for feat, d in deltas.items():
                if feat in corr_with_exam.index and feat in df.columns:
                    feat_std = df[feat].std()
                    exam_std = df["ExamScore"].std() if "ExamScore" in df.columns else 10
                    contrib[feat] = abs(corr_with_exam[feat] * (d / (feat_std+1e-9)) * exam_std * 0.5)
            if contrib:
                top = sorted(contrib.items(), key=lambda x: x[1], reverse=True)[:3]
                for feat, imp in top:
                    cor = corr_with_exam.get(feat, 0)
                    st.markdown(f"""
                    <div class='rec-card' style='border-left-color:#FFD166;'>
                        <b>📌 {feat}</b> — korelasi dengan nilai: <span style='color:#FFD166;'>{cor:.3f}</span><br>
                        <span style='color:#94A3B8;font-size:.88rem;'>
                            Kontribusi estimasi perubahan nilai: <span style='color:{ACCENT};font-weight:700;'>±{imp:.2f} poin</span>
                        </span>
                    </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  PAGE: REKOMENDASI
# ════════════════════════════════════════════════════════════
elif "Rekomendasi" in page:
    st.markdown('<p class="section-head">💡 Sistem Rekomendasi Akademik</p>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style='background:{CARD2};border:1px solid {BORDER};border-radius:14px;
                padding:18px 22px;margin-bottom:28px;'>
        <div style='font-family:"Sora",sans-serif;font-size:.9rem;color:#94A3B8;line-height:1.7;'>
            Rekomendasi intervensi akademik yang dipersonalisasi per cluster mahasiswa.
        </div>
    </div>""", unsafe_allow_html=True)

    for cluster_lbl in ["C0-Active Learners","C1-Consistent Performers","C2-High Performers","C3-Growth Potential"]:
        if cluster_lbl not in all_labels: continue
        col  = CLUSTER_COLORS.get(cluster_lbl, ACCENT)
        icon = CLUSTER_ICONS.get(cluster_lbl, "📊")
        desc = CLUSTER_DESC.get(cluster_lbl, "")
        recs = RECOMMENDATIONS.get(cluster_lbl, [])
        cd   = df[df["ClusterLabel"]==cluster_lbl]
        avg_e = cd["ExamScore"].mean() if "ExamScore" in cd.columns else 0
        avg_s = cd["StudyHours"].mean() if "StudyHours" in cd.columns else 0

        with st.expander(f"{icon}  {cluster_lbl}  —  {len(cd)} Mahasiswa", expanded=(cluster_lbl=="C3-Growth Potential")):
            c1r, c2r = st.columns([1,1.6])
            with c1r:
                st.markdown(f"""
                <div style='background:{CARD};border:1px solid {col}40;border-radius:14px;padding:22px 20px;'>
                    <div style='font-family:"Space Mono",monospace;font-size:.7rem;color:{col};text-transform:uppercase;margin-bottom:10px;'>Statistik</div>
                    <div style='font-family:"Sora",sans-serif;font-size:.82rem;color:#94A3B8;margin-bottom:14px;'>{desc}</div>
                    <div style='display:flex;justify-content:space-between;margin:8px 0;'>
                        <span style='font-family:"Space Mono",monospace;font-size:.68rem;color:#64748B;'>MAHASISWA</span>
                        <span style='font-family:"Space Mono",monospace;font-size:.82rem;color:{TEXT};font-weight:700;'>{len(cd)}</span>
                    </div>
                    <div style='display:flex;justify-content:space-between;margin:8px 0;'>
                        <span style='font-family:"Space Mono",monospace;font-size:.68rem;color:#64748B;'>AVG NILAI</span>
                        <span style='font-family:"Space Mono",monospace;font-size:.82rem;color:{col};font-weight:700;'>{avg_e:.1f}</span>
                    </div>
                    <div style='display:flex;justify-content:space-between;margin:8px 0;'>
                        <span style='font-family:"Space Mono",monospace;font-size:.68rem;color:#64748B;'>AVG JAM BELAJAR</span>
                        <span style='font-family:"Space Mono",monospace;font-size:.82rem;color:{TEXT};font-weight:700;'>{avg_s:.1f} h</span>
                    </div>
                </div>""", unsafe_allow_html=True)
            with c2r:
                st.markdown(f"""
                <div style='font-family:"Space Mono",monospace;font-size:.7rem;color:{col};
                            text-transform:uppercase;margin-bottom:12px;letter-spacing:.1em;'>
                    ── Rekomendasi Intervensi Akademik ──
                </div>""", unsafe_allow_html=True)
                for r in recs:
                    st.markdown(f"<div class='rec-card' style='border-left-color:{col};'>{r}</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  PAGE: DOWNLOAD
# ════════════════════════════════════════════════════════════
elif "Download" in page:
    st.markdown('<p class="section-head">📥 Unduh Laporan & Data</p>', unsafe_allow_html=True)

    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        st.markdown(f"""
        <div style='background:{CARD2};border:1px solid {BORDER};border-radius:14px;padding:24px 20px;text-align:center;margin-bottom:16px;'>
            <div style='font-size:2.5rem;margin-bottom:10px;'>📄</div>
            <div style='font-family:"Space Mono",monospace;font-size:.8rem;color:{ACCENT};text-transform:uppercase;margin-bottom:8px;'>CSV Data</div>
            <div style='font-family:"Sora",sans-serif;font-size:.82rem;color:#94A3B8;margin-bottom:16px;'>Data lengkap hasil segmentasi.</div>
        </div>""", unsafe_allow_html=True)
        st.download_button("⬇️  Unduh CSV", data=dff.to_csv(index=False).encode("utf-8"),
                           file_name="segmentasi_mahasiswa.csv", mime="text/csv", use_container_width=True)

    with col_d2:
        st.markdown(f"""
        <div style='background:{CARD2};border:1px solid {BORDER};border-radius:14px;padding:24px 20px;text-align:center;margin-bottom:16px;'>
            <div style='font-size:2.5rem;margin-bottom:10px;'>📊</div>
            <div style='font-family:"Space Mono",monospace;font-size:.8rem;color:#00D68F;text-transform:uppercase;margin-bottom:8px;'>Excel Report</div>
            <div style='font-family:"Sora",sans-serif;font-size:.82rem;color:#94A3B8;margin-bottom:16px;'>Laporan Excel multi-sheet.</div>
        </div>""", unsafe_allow_html=True)
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            dff.to_excel(writer, sheet_name="Data Mahasiswa", index=False)
            pcols = [c for c in ["StudyHours","Attendance","ExamScore","EngagementScore"] if c in dff.columns]
            sx = dff.groupby("ClusterLabel")[pcols].mean().round(2)
            sx["Jumlah"] = dff.groupby("ClusterLabel").size()
            sx["Pct (%)"] = (sx["Jumlah"]/len(dff)*100).round(1)
            sx.to_excel(writer, sheet_name="Ringkasan Cluster")
        buf.seek(0)
        st.download_button("⬇️  Unduh Excel", data=buf,
                           file_name="laporan_segmentasi_mahasiswa.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)

    with col_d3:
        st.markdown(f"""
        <div style='background:{CARD2};border:1px solid {BORDER};border-radius:14px;padding:24px 20px;text-align:center;margin-bottom:16px;'>
            <div style='font-size:2.5rem;margin-bottom:10px;'>📋</div>
            <div style='font-family:"Space Mono",monospace;font-size:.8rem;color:#FF6B35;text-transform:uppercase;margin-bottom:8px;'>Statistik</div>
            <div style='font-family:"Sora",sans-serif;font-size:.82rem;color:#94A3B8;margin-bottom:16px;'>Statistik deskriptif semua fitur.</div>
        </div>""", unsafe_allow_html=True)
        num_stat = dff.select_dtypes(include=np.number).columns.tolist()
        st.download_button("⬇️  Unduh Statistik", data=dff[num_stat].describe().round(3).to_csv().encode("utf-8"),
                           file_name="statistik_deskriptif.csv", mime="text/csv", use_container_width=True)

    st.markdown(f"<hr style='border-color:{BORDER};margin:28px 0 20px;'>", unsafe_allow_html=True)
    st.markdown('<p class="section-head">📊 Preview Data</p>', unsafe_allow_html=True)
    st.dataframe(dff.head(20).reset_index(drop=True), use_container_width=True, height=300)

    st.markdown(f"<hr style='border-color:{BORDER};margin:24px 0 20px;'>", unsafe_allow_html=True)
    st.markdown('<p class="section-head">📋 Ringkasan Cluster</p>', unsafe_allow_html=True)
    pcols2 = [c for c in ["StudyHours","Attendance","ExamScore","EngagementScore","AcademicIndex"] if c in dff.columns]
    s2 = dff.groupby("ClusterLabel")[pcols2].mean().round(2)
    s2["Jumlah Mahasiswa"] = dff.groupby("ClusterLabel").size()
    s2["Persentase (%)"]   = (s2["Jumlah Mahasiswa"]/len(dff)*100).round(1)
    st.dataframe(s2.style.background_gradient(cmap="Blues", subset=pcols2).format("{:.2f}", subset=pcols2),
                 use_container_width=True)


# ════════════════════════════════════════════════════════════
#  FOOTER
# ════════════════════════════════════════════════════════════
st.markdown(f"""
<hr style='border-color:{BORDER};margin:40px 0 20px;'>
<div style='text-align:center;padding:12px 0 24px;'>
    <div style='font-family:"Sora",sans-serif;font-size:.82rem;color:#475569;margin-bottom:4px;'>
        Segmentasi Karakteristik dan Pola Belajar Mahasiswa
    </div>
    <div style='font-family:"Space Mono",monospace;font-size:.65rem;color:#334155;letter-spacing:.1em;margin-top:6px;'>
        Python · Pandas · Scikit-Learn · Plotly · Seaborn · Streamlit &nbsp;|&nbsp; K-Means · PCA · Silhouette
    </div>
</div>""", unsafe_allow_html=True)
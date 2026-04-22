# ============================================================
# app.py — Haviland · BĐS Đà Nẵng · v3.0 (2 tabs)
# ============================================================
import os, warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ── Page config (PHẢI là lệnh đầu tiên) ─────────────────────
st.set_page_config(
    page_title="Haviland · BĐS Đà Nẵng",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS — Inter font, zinc/slate palette, card shadows
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,opsz,wght@0,14..32,300;0,14..32,400;0,14..32,500;0,14..32,600;0,14..32,700;0,14..32,800&display=swap');

/* ── Global reset ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"], .stMarkdown, .stText,
.stSelectbox, .stSlider, .stCheckbox, .stButton,
.stNumberInput, .stTextInput, .stRadio, .stDataFrame {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ── Background ── */
.main, [data-testid="stAppViewContainer"] > .main {
    background: #F8FAFC;
}
.block-container { padding: 1.75rem 2.25rem 3rem 2.25rem !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0F172A !important;
    border-right: 1px solid rgba(255,255,255,0.06);
    padding-top: 0 !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }
[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
[data-testid="stSidebar"] .stRadio label { font-size: 0.9rem !important; line-height: 2; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.08) !important; }

/* ── Typography ── */
h1,h2,h3,h4,h5,h6 { font-family: 'Inter', sans-serif !important; font-weight: 700; color: #0F172A; }
p, li, span, div { font-family: 'Inter', sans-serif !important; }

/* ── Card ── */
.hv-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.03);
}
.hv-card-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #475569;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ── KPI card ── */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.1rem 1.3rem 1rem 1.3rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    position: relative;
}
.kpi-card-accent {
    position: absolute; top: 0; left: 0;
    width: 3px; height: 100%;
    border-radius: 12px 0 0 12px;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: #94A3B8;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.1;
    letter-spacing: -0.02em;
}
.kpi-sub {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-top: 0.3rem;
}

/* ── Result box ── */
.result-hero {
    background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 60%, #2563EB 100%);
    border-radius: 16px;
    padding: 1.75rem 2rem;
    text-align: center;
    color: #FFFFFF;
    box-shadow: 0 8px 32px rgba(29,78,216,0.25);
    margin-bottom: 1rem;
}
.result-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    opacity: 0.7;
    margin-bottom: 0.5rem;
}
.result-price {
    font-size: 3.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1;
}
.result-unit { font-size: 1.2rem; font-weight: 400; opacity: 0.75; }
.result-range {
    margin-top: 0.6rem;
    font-size: 0.82rem;
    opacity: 0.7;
    font-weight: 500;
}

/* ── Risk badge ── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.badge-low    { background: #DCFCE7; color: #166534; }
.badge-medium { background: #FEF9C3; color: #854D0E; }
.badge-high   { background: #FEE2E2; color: #991B1B; }
.badge-info   { background: #EFF6FF; color: #1D4ED8; }

/* ── SHAP bar ── */
.shap-item { margin: 6px 0; }
.shap-feature-name {
    font-size: 0.8rem;
    font-weight: 500;
    color: #334155;
    margin-bottom: 3px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 280px;
}
.shap-track { height: 8px; background: #F1F5F9; border-radius: 4px; overflow: hidden; }
.shap-fill-pos { height: 100%; border-radius: 4px; background: linear-gradient(90deg, #3B82F6, #1D4ED8); }
.shap-fill-neg { height: 100%; border-radius: 4px; background: linear-gradient(90deg, #FB923C, #EF4444); }
.shap-direction {
    font-size: 0.72rem; font-weight: 600;
    margin-top: 2px;
}
.shap-pos { color: #1D4ED8; }
.shap-neg { color: #EF4444; }

/* ── Streamlit element cleanup ── */
[data-testid="stMetricValue"] { font-size: 1.5rem !important; font-weight: 700 !important; }
.stButton > button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
.stSelectbox label, .stSlider label, .stCheckbox label,
.stNumberInput label, .stTextInput label, .stRadio label {
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    color: #374151 !important;
}
div[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #F1F5F9; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CONSTANTS
# ============================================================
MODELS_DIR = "models"
COLORS = {
    "navy":    "#1E3A8A",
    "blue":    "#3B82F6",
    "slate":   "#475569",
    "emerald": "#059669",
    "amber":   "#D97706",
    "red":     "#DC2626",
    "bg":      "#F8FAFC",
}
CHART_PALETTE = ["#1D4ED8","#10B981","#F59E0B","#8B5CF6","#EF4444","#06B6D4","#EC4899","#84CC16"]

DISTRICT_CENTER_FALLBACK = {
    "Ngũ Hành Sơn - Ven Biển (An Thượng)": (16.048, 108.219),
    "Ngũ Hành Sơn - Trung Tâm (Mỹ An)":   (16.043, 108.207),
    "Ngũ Hành Sơn - Phía Tây (FPT)":       (16.029, 108.197),
    "Ngũ Hành Sơn":                         (16.040, 108.207),
    "Sơn Trà":                              (16.066, 108.233),
    "Hải Châu":                             (16.062, 108.219),
    "Thanh Khê":                            (16.069, 108.206),
    "Liên Chiểu":                           (16.089, 108.162),
    "Liên chiểu":                           (16.089, 108.162),
    "Cẩm Lệ":                              (16.035, 108.192),
}


# ============================================================
# DATA & MODEL LOADERS
# ============================================================
@st.cache_data(show_spinner=False)
def load_data():
    try:
        df = pd.read_csv("haviland_clean.csv")
        for candidate in ["Giá_thuê_num", "Giá thuê (VND)", "Giá_thực", "Gia_thue"]:
            if candidate in df.columns:
                df["_gia_vnd"] = pd.to_numeric(df[candidate], errors="coerce")
                break
        else:
            for c in df.columns:
                if "giá" in c.lower() or "gia" in c.lower():
                    try:
                        df["_gia_vnd"] = pd.to_numeric(df[c], errors="coerce")
                        break
                    except Exception:
                        pass
        if "_gia_vnd" not in df.columns:
            df["_gia_vnd"] = 5_000_000
        if "Tình trạng" not in df.columns:
            df["Tình trạng"] = "Đang thuê"
        return df
    except FileNotFoundError:
        st.error("❌ Không tìm thấy `haviland_clean.csv`. Đặt file vào cùng thư mục với app.py.")
        st.stop()


@st.cache_resource(show_spinner=False)
def load_models():
    out = {}
    mapping = {
        "rf":           "random_forest.pkl",
        "xgb":          "xgboost.pkl",
        "lgbm":         "lightgbm.pkl",
        "lr":           "linear_regression.pkl",
        "shap_exp":     "shap_explainer.pkl",
        "feature_names":"feature_names.pkl",
        "street_coords":"street_coords.pkl",
        "dist_centers": "district_centers.pkl",
    }
    for key, fname in mapping.items():
        path = os.path.join(MODELS_DIR, fname)
        try:
            out[key] = joblib.load(path) if os.path.exists(path) else None
        except Exception:
            out[key] = None
    return out


# ── Load everything ──────────────────────────────────────────
df   = load_data()
M    = load_models()

# ── Resolve column names ─────────────────────────────────────
GIA_COL    = "_gia_vnd"
LOAI_COL   = next((c for c in ["Loại phòng (Room)", "Loại_phòng", "loai_phong"] if c in df.columns), df.columns[0])
QUAN_COL   = next((c for c in ["Quận", "Quan"] if c in df.columns), df.columns[0])
DT_COL     = next((c for c in ["Diện_tích_num", "Diện tích (m2)", "dien_tich"] if c in df.columns), None)
MGR_COL    = next((c for c in ["Quản lý", "quan_ly"] if c in df.columns), None)
MATOA_COL  = next((c for c in ["Mã_tòa", "Tòa nhà"] if c in df.columns), None)
DIACHI_COL = next((c for c in ["Địa chỉ"] if c in df.columns), None)

FEATURE_NAMES  = M.get("feature_names") or []
STREET_COORDS  = M.get("street_coords") or {}
DIST_CENTERS   = M.get("dist_centers")  or DISTRICT_CENTER_FALLBACK
BEST_MODEL     = M.get("rf") or M.get("xgb") or M.get("lgbm")


# ============================================================
# UTILITIES
# ============================================================
def chart_style(fig, height=320):
    fig.update_layout(
        template="plotly_white",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#374151"),
        margin=dict(t=28, l=8, r=8, b=8),
        height=height,
        xaxis=dict(showgrid=False, zeroline=False, showline=False,
                   tickfont=dict(size=11)),
        yaxis=dict(showgrid=True, zeroline=False, showline=False,
                   gridcolor="#F1F5F9", gridwidth=1, tickfont=dict(size=11)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11),
                    orientation="h", y=1.06, xanchor="center", x=0.5),
    )
    return fig


def kpi_card(col, accent, icon, label, value, sub=""):
    with col:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-card-accent" style="background:{accent}"></div>
            <div class="kpi-label">{icon}&nbsp; {label}</div>
            <div class="kpi-value">{value}</div>
            {"<div class='kpi-sub'>" + sub + "</div>" if sub else ""}
        </div>""", unsafe_allow_html=True)


def badge(label):
    if "Thấp" in label:
        return f'<span class="badge badge-low">● {label}</span>'
    elif "Trung" in label:
        return f'<span class="badge badge-medium">● {label}</span>'
    elif "Cao" in label:
        return f'<span class="badge badge-high">● {label}</span>'
    return f'<span class="badge badge-info">{label}</span>'


def get_coords(address, quan):
    """Ưu tiên tra cứu theo tên đường trong địa chỉ, rồi mới fallback trung tâm quận."""
    if isinstance(address, str) and address.strip():
        addr_l = address.lower()
        best, best_len = None, 0
        for k in STREET_COORDS:
            if k.lower() in addr_l and len(k) > best_len:
                best, best_len = k, len(k)
        if best:
            return STREET_COORDS[best], "street"
    if isinstance(quan, str):
        q_l = quan.lower()
        for k, v in DIST_CENTERS.items():
            if k.lower() in q_l or q_l in k.lower():
                return v, "district"
    return (16.058, 108.218), "default"


def build_X(quan, loai, dien_tich, noi_that, tien_ich, address):
    """Build feature vector cho model. Model target = log(Giá_thuê_num)."""
    coords, _ = get_coords(address, quan)
    lat, lon  = coords
    row = {
        "Diện_tích_num": dien_tich,
        "Tổng_tiện_ích": sum(tien_ich.values()),
        "lat": lat, "lon": lon,
        "Có_MáyGiặt_Riêng":  int(tien_ich.get("may_giat", 0)),
        "Có_BếpRiêng":        int(tien_ich.get("bep", 0)),
        "Có_BanCông":         int(tien_ich.get("ban_cong", 0)),
        "Có_ThangMáy":        int(tien_ich.get("thang_may", 0)),
        "Có_HồBơi":           int(tien_ich.get("ho_boi", 0)),
        "Có_Gym":             int(tien_ich.get("gym", 0)),
        "Có_DọnPhòng":        int(tien_ich.get("don_phong", 0)),
        "Có_BảoVệ":           int(tien_ich.get("bao_ve", 0)),
        "Có_WiFi":            int(tien_ich.get("wifi", 0)),
    }
    # One-hot Quận và Loại phòng — set nhiều prefix để đảm bảo khớp feature_names
    row[f"Quận_{quan}"] = 1
    for pfx in [f"{LOAI_COL}_", "Loại phòng (Room)_", "Loại_phòng_"]:
        row[f"{pfx}{loai}"] = 1
    # Nội thất theo input
    if noi_that:
        row[f"Mức_nội_thất_{noi_that}"] = 1
    row["Hình thức thanh toán_1 Tháng"] = 1
    row["Hình thức nhận cọc_1 Tháng"]  = 1
    X = pd.DataFrame([row])
    if FEATURE_NAMES:
        for c in FEATURE_NAMES:
            if c not in X.columns:
                X[c] = 0
        return X[FEATURE_NAMES], lat, lon
    return X, lat, lon


def predict_price(X):
    """Model output = log(Giá_thuê_num) → expm1 để ra VNĐ → chia 1e6 = triệu."""
    if BEST_MODEL is None:
        return None
    raw = BEST_MODEL.predict(X)[0]
    gia_vnd = float(np.expm1(raw))
    gia_tr  = gia_vnd / 1_000_000
    return round(gia_tr, 2)


def compute_shap(X):
    exp = M.get("shap_exp")
    if exp is None:
        return []
    try:
        sv = exp.shap_values(X)
        if isinstance(sv, list): sv = sv[0]
        arr = sv[0] if sv.ndim > 1 else sv
        names = FEATURE_NAMES or [f"f{i}" for i in range(len(arr))]
        top = sorted(zip(names, arr), key=lambda x: abs(x[1]), reverse=True)[:5]
        max_abs = max(abs(v) for _, v in top) or 1
        return [(n, v, abs(v)/max_abs) for n, v in top]
    except Exception:
        return []


@st.cache_data(show_spinner=False)
def get_addresses_by_quan():
    """Lấy 30 địa chỉ nhiều phòng nhất mỗi quận để gợi ý cho user."""
    if DIACHI_COL is None:
        return {}
    out = {}
    for q in df[QUAN_COL].dropna().unique():
        sub = df[df[QUAN_COL] == q][DIACHI_COL].dropna()
        out[q] = sub.value_counts().head(30).index.tolist()
    return out


ADDRESSES_BY_QUAN = get_addresses_by_quan()


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style="background:#1E3A8A; padding:1.5rem 1.25rem 1.25rem;
                margin:-1rem -1rem 0 -1rem;">
        <div style="font-size:1.5rem; margin-bottom:0.3rem;">🏢</div>
        <div style="font-size:1.1rem; font-weight:800; color:#F8FAFC;
                    letter-spacing:-0.02em;">Haviland</div>
        <div style="font-size:0.72rem; color:#93C5FD; margin-top:2px;
                    font-weight:500; letter-spacing:0.05em;">
            BĐS Đà Nẵng · 2025
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    MENU_OPTIONS = [
        "📈  Thị trường",
        "🔮  Dự báo thông minh",
    ]
    menu = st.radio("", MENU_OPTIONS, label_visibility="collapsed")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.markdown("""<hr style='border-color:rgba(255,255,255,0.08);margin:0'>""",
                unsafe_allow_html=True)

    n_p = len(df)
    avg_g = df[GIA_COL].dropna().mean() / 1_000_000
    n_t = df[MATOA_COL].nunique() if MATOA_COL else 0
    st.markdown(f"""
    <div style="padding:0.9rem 0; font-size:0.76rem; line-height:2.1; color:#94A3B8;">
        🏗️ Tòa nhà &nbsp;<b style='color:#CBD5E1;float:right'>{n_t:,}</b><br>
        🚪 Phòng &nbsp;<b style='color:#CBD5E1;float:right'>{n_p:,}</b><br>
        💰 Giá TB &nbsp;<b style='color:#CBD5E1;float:right'>{avg_g:.1f} tr</b>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# ═══════════════ TAB 1: THỊ TRƯỜNG ═══════════════
# ============================================================
if "Thị trường" in menu:
    st.markdown("## 📈 Thị trường thuê nhà Đà Nẵng")
    st.markdown("<p style='color:#64748B;font-size:0.88rem;margin-top:-0.5rem;margin-bottom:1.5rem;'>Tổng quan thị trường · Dữ liệu thực tế 2025 · Sử dụng bộ lọc để khám phá sâu hơn</p>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # BỘ LỌC TOÀN CỤC
    # ═══════════════════════════════════════════════════════
    st.markdown('<div class="hv-card">', unsafe_allow_html=True)
    st.markdown('<div class="hv-card-title">🔍 Bộ lọc dữ liệu</div>', unsafe_allow_html=True)

    fcol1, fcol2, fcol3, fcol4 = st.columns([2, 2, 2, 2])

    with fcol1:
        quan_opts = sorted(df[QUAN_COL].dropna().unique().tolist())
        sel_quans = st.multiselect("📍 Quận / Khu vực", quan_opts,
                                    default=quan_opts,
                                    help="Chọn 1 hoặc nhiều quận (mặc định: tất cả)")

    with fcol2:
        loai_opts = sorted(df[LOAI_COL].dropna().unique().tolist())
        sel_loais = st.multiselect("🏠 Loại phòng", loai_opts,
                                    default=loai_opts)

    with fcol3:
        gia_min = float(df[GIA_COL].dropna().min() / 1e6)
        gia_max = float(df[GIA_COL].dropna().quantile(0.99) / 1e6)
        gia_range = st.slider("💰 Khoảng giá (triệu/tháng)",
                               min_value=float(round(gia_min, 1)),
                               max_value=float(round(gia_max, 1)),
                               value=(float(round(gia_min, 1)),
                                      float(round(gia_max, 1))),
                               step=0.5)

    with fcol4:
        if DT_COL:
            dt_min = float(df[DT_COL].dropna().min())
            dt_max = float(df[DT_COL].dropna().quantile(0.99))
            dt_range = st.slider("📐 Diện tích (m²)",
                                  min_value=float(round(dt_min)),
                                  max_value=float(round(dt_max)),
                                  value=(float(round(dt_min)),
                                         float(round(dt_max))),
                                  step=5.0)
        else:
            dt_range = None

    st.markdown('</div>', unsafe_allow_html=True)

    # ── Áp dụng filter ──
    dff = df.copy()
    if sel_quans:
        dff = dff[dff[QUAN_COL].isin(sel_quans)]
    if sel_loais:
        dff = dff[dff[LOAI_COL].isin(sel_loais)]
    dff = dff[(dff[GIA_COL] / 1e6 >= gia_range[0]) &
              (dff[GIA_COL] / 1e6 <= gia_range[1])]
    if dt_range and DT_COL:
        dff = dff[(dff[DT_COL] >= dt_range[0]) & (dff[DT_COL] <= dt_range[1])]

    if len(dff) == 0:
        st.warning("⚠️ Không có dữ liệu khớp với bộ lọc. Vui lòng nới rộng điều kiện.")
        st.stop()

    # ═══════════════════════════════════════════════════════
    # KPIs
    # ═══════════════════════════════════════════════════════
    n_toa      = dff[MATOA_COL].nunique() if MATOA_COL else 0
    n_phong    = len(dff)
    avg_gia_tr = dff[GIA_COL].dropna().mean() / 1e6
    med_gia_tr = dff[GIA_COL].dropna().median() / 1e6
    ty_le_lap  = (dff["Tình trạng"] == "Đang thuê").mean() * 100 if "Tình trạng" in dff.columns else 0
    avg_dt     = dff[DT_COL].mean() if DT_COL else 0
    gia_m2     = (dff[GIA_COL] / dff[DT_COL]).dropna().median() if DT_COL else 0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpi_card(c1, COLORS["navy"],    "🏗️", "Tòa nhà",        f"{n_toa:,}")
    kpi_card(c2, COLORS["blue"],    "🚪", "Phòng",           f"{n_phong:,}")
    kpi_card(c3, COLORS["emerald"], "💰", "Giá TB",          f"{avg_gia_tr:.1f} tr",
             sub=f"Trung vị: {med_gia_tr:.1f} tr")
    kpi_card(c4, COLORS["amber"],   "📊", "Tỉ lệ lấp đầy",   f"{ty_le_lap:.0f}%")
    kpi_card(c5, "#8B5CF6",         "📐", "Diện tích TB",    f"{avg_dt:.0f} m²")
    kpi_card(c6, COLORS["red"],     "💎", "Giá / m²",        f"{gia_m2/1000:.0f}k",
             sub="VNĐ/m² (trung vị)")

    st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # ROW 1: Giá TB quận + Pie loại phòng
    # ═══════════════════════════════════════════════════════
    r1l, r1r = st.columns([3, 2])

    with r1l:
        st.markdown('<div class="hv-card">', unsafe_allow_html=True)
        st.markdown('<div class="hv-card-title">🏷️ Giá thuê trung bình theo Quận</div>', unsafe_allow_html=True)
        aq = dff.groupby(QUAN_COL)[GIA_COL].agg(["mean","median","count"]).reset_index()
        aq["mean_tr"]   = aq["mean"]   / 1e6
        aq["median_tr"] = aq["median"] / 1e6
        aq = aq.sort_values("mean_tr", ascending=True)

        fig1 = go.Figure()
        fig1.add_trace(go.Bar(
            y=aq[QUAN_COL], x=aq["mean_tr"], orientation="h", name="Trung bình",
            marker=dict(color=aq["mean_tr"],
                        colorscale=[[0,"#BFDBFE"],[0.5,"#3B82F6"],[1,"#1D4ED8"]],
                        showscale=False),
            text=[f"{v:.1f} tr" for v in aq["mean_tr"]], textposition="outside",
            textfont=dict(size=11, color="#374151"),
            customdata=aq["count"],
            hovertemplate="<b>%{y}</b><br>TB: %{x:.1f} tr<br>Số phòng: %{customdata:,}<extra></extra>",
        ))
        fig1.add_trace(go.Scatter(
            y=aq[QUAN_COL], x=aq["median_tr"], mode="markers", name="Trung vị",
            marker=dict(symbol="diamond", size=10, color="#F59E0B",
                        line=dict(width=1.5, color="#FFFFFF")),
            hovertemplate="Trung vị: %{x:.1f} tr<extra></extra>",
        ))
        chart_style(fig1, 360)
        fig1.update_layout(xaxis_title="Triệu VNĐ / tháng",
                           yaxis_title="", bargap=0.35)
        st.plotly_chart(fig1, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with r1r:
        st.markdown('<div class="hv-card">', unsafe_allow_html=True)
        st.markdown('<div class="hv-card-title">🥧 Cơ cấu loại hình phòng</div>', unsafe_allow_html=True)
        lc = dff[LOAI_COL].value_counts().reset_index()
        lc.columns = ["Loại", "n"]
        fig2 = px.pie(lc, names="Loại", values="n", hole=0.58,
                      color_discrete_sequence=["#1D4ED8","#3B82F6","#60A5FA","#93C5FD","#BFDBFE","#6366F1","#A78BFA"])
        fig2.update_traces(
            textinfo="label+percent", textfont_size=11,
            hovertemplate="<b>%{label}</b><br>%{value:,} phòng (%{percent})<extra></extra>",
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", template="plotly_white",
            margin=dict(t=10,l=0,r=0,b=0), height=360,
            showlegend=False,
            annotations=[dict(text=f"<b>{len(dff):,}</b><br><span style='font-size:11px;color:#94A3B8'>phòng</span>",
                              x=0.5, y=0.5, showarrow=False,
                              font=dict(size=16, family="Inter", color="#0F172A"))],
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # ROW 2: Tỉ lệ lấp đầy + Scatter Giá vs Diện tích
    # ═══════════════════════════════════════════════════════
    r2l, r2r = st.columns([3, 2])

    with r2l:
        st.markdown('<div class="hv-card">', unsafe_allow_html=True)
        st.markdown('<div class="hv-card-title">📈 Tỉ lệ lấp đầy theo Quận</div>', unsafe_allow_html=True)
        if "Tình trạng" in dff.columns:
            sc = dff.groupby([QUAN_COL,"Tình trạng"]).size().reset_index(name="n")
            tot = dff.groupby(QUAN_COL).size().reset_index(name="t")
            sc = sc.merge(tot, on=QUAN_COL)
            sc["pct"] = (sc["n"] / sc["t"] * 100).round(1)
            sc = sc[sc["Tình trạng"].isin(["Đang thuê","Trống"])]
            fig3 = px.bar(sc, x=QUAN_COL, y="pct", color="Tình trạng",
                          color_discrete_map={"Đang thuê":"#10B981","Trống":"#F87171"},
                          barmode="group", text="pct")
            fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                               textfont=dict(size=10))
            chart_style(fig3, 320)
            fig3.update_layout(xaxis_title="", yaxis_title="Tỉ lệ (%)", bargap=0.25)
            fig3.update_xaxes(tickangle=-15)
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Không có cột Tình trạng.")
        st.markdown('</div>', unsafe_allow_html=True)

    with r2r:
        st.markdown('<div class="hv-card">', unsafe_allow_html=True)
        st.markdown('<div class="hv-card-title">🎯 Giá vs. Diện tích</div>', unsafe_allow_html=True)
        if DT_COL:
            sample_df = dff.sample(min(2500, len(dff)), random_state=42) if len(dff) > 2500 else dff.copy()
            sample_df["_gia_tr"] = sample_df[GIA_COL] / 1e6
            fig_sc = px.scatter(
                sample_df, x=DT_COL, y="_gia_tr",
                color=QUAN_COL,
                opacity=0.55,
                color_discrete_sequence=CHART_PALETTE,
                hover_data={LOAI_COL: True, QUAN_COL: False, "_gia_tr": ":.1f"},
            )
            fig_sc.update_traces(marker=dict(size=5, line=dict(width=0)))
            chart_style(fig_sc, 320)
            fig_sc.update_layout(
                xaxis_title="Diện tích (m²)",
                yaxis_title="Giá (triệu / tháng)",
                showlegend=False,
            )
            st.plotly_chart(fig_sc, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # ROW 3: Violin phân phối giá
    # ═══════════════════════════════════════════════════════
    st.markdown('<div class="hv-card">', unsafe_allow_html=True)
    st.markdown('<div class="hv-card-title">📊 Phân phối giá thuê theo Quận</div>', unsafe_allow_html=True)
    quans_list = dff[QUAN_COL].dropna().value_counts().index.tolist()
    fig5 = go.Figure()
    for i, q in enumerate(quans_list):
        vals = dff[dff[QUAN_COL]==q][GIA_COL].dropna() / 1e6
        fig5.add_trace(go.Violin(
            y=vals, name=q, box_visible=True, meanline_visible=True,
            fillcolor=CHART_PALETTE[i % len(CHART_PALETTE)],
            line_color="rgba(0,0,0,0.2)", opacity=0.75,
            hovertemplate=f"<b>{q}</b><br>%{{y:.1f}} tr<extra></extra>",
        ))
    chart_style(fig5, 380)
    fig5.update_layout(yaxis_title="Triệu VNĐ / tháng", showlegend=False)
    fig5.update_xaxes(tickangle=-15)
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # ROW 4: Top địa chỉ đắt nhất + Top quản lý
    # ═══════════════════════════════════════════════════════
    r4l, r4r = st.columns(2)

    with r4l:
        st.markdown('<div class="hv-card">', unsafe_allow_html=True)
        st.markdown('<div class="hv-card-title">🏆 Top 10 địa chỉ có giá cao nhất</div>', unsafe_allow_html=True)
        if DIACHI_COL:
            top_addr = (dff.groupby(DIACHI_COL)
                           .agg(gia_tb=(GIA_COL, "mean"),
                                n=(GIA_COL, "count"))
                           .reset_index())
            top_addr = top_addr[top_addr["n"] >= 3]
            top_addr["gia_tr"] = top_addr["gia_tb"] / 1e6
            top_addr = top_addr.sort_values("gia_tr", ascending=False).head(10)
            top_addr = top_addr.sort_values("gia_tr", ascending=True)

            if len(top_addr) > 0:
                fig_top = go.Figure(go.Bar(
                    y=top_addr[DIACHI_COL], x=top_addr["gia_tr"],
                    orientation="h",
                    marker=dict(color=top_addr["gia_tr"],
                                colorscale=[[0,"#FEE2E2"],[1,"#DC2626"]],
                                showscale=False),
                    text=[f"{v:.1f} tr" for v in top_addr["gia_tr"]],
                    textposition="outside",
                    textfont=dict(size=10),
                    customdata=top_addr["n"],
                    hovertemplate="<b>%{y}</b><br>Giá TB: %{x:.1f} tr<br>%{customdata} phòng<extra></extra>",
                ))
                chart_style(fig_top, 360)
                fig_top.update_layout(xaxis_title="Triệu VNĐ / tháng", yaxis_title="",
                                       bargap=0.3)
                st.plotly_chart(fig_top, use_container_width=True)
            else:
                st.info("Không đủ dữ liệu (cần ≥3 phòng/địa chỉ).")
        st.markdown('</div>', unsafe_allow_html=True)

    with r4r:
        st.markdown('<div class="hv-card">', unsafe_allow_html=True)
        st.markdown('<div class="hv-card-title">👤 Phòng theo Quản lý (Top 10)</div>', unsafe_allow_html=True)
        if MGR_COL:
            mg = dff.groupby(MGR_COL).size().sort_values(ascending=False).head(10).reset_index(name="n")
            mg = mg.sort_values("n", ascending=True)
            fig4 = px.bar(mg, y=MGR_COL, x="n", orientation="h", text="n",
                          color="n", color_continuous_scale=["#BFDBFE","#1D4ED8"])
            fig4.update_traces(texttemplate="%{text:,}", textposition="outside",
                               textfont=dict(size=10))
            fig4.update_layout(coloraxis_showscale=False)
            chart_style(fig4, 360)
            fig4.update_layout(xaxis_title="Số phòng", yaxis_title="", bargap=0.3)
            st.plotly_chart(fig4, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # ROW 5: Heatmap Quận × Loại phòng
    # ═══════════════════════════════════════════════════════
    st.markdown('<div class="hv-card">', unsafe_allow_html=True)
    st.markdown('<div class="hv-card-title">🗺️ Bản đồ nhiệt — Giá TB theo Quận × Loại phòng</div>', unsafe_allow_html=True)
    heat = (dff.groupby([QUAN_COL, LOAI_COL])[GIA_COL]
               .mean().reset_index())
    heat[GIA_COL] = heat[GIA_COL] / 1e6
    heat_pivot = heat.pivot(index=QUAN_COL, columns=LOAI_COL, values=GIA_COL)

    fig_hm = go.Figure(go.Heatmap(
        z=heat_pivot.values,
        x=heat_pivot.columns.tolist(),
        y=heat_pivot.index.tolist(),
        colorscale=[[0,"#EFF6FF"],[0.35,"#93C5FD"],[0.7,"#3B82F6"],[1,"#1E3A8A"]],
        text=[[f"{v:.1f}" if pd.notna(v) else "" for v in row] for row in heat_pivot.values],
        texttemplate="%{text}",
        textfont=dict(size=11, color="#0F172A"),
        hovertemplate="<b>%{y}</b> · %{x}<br>Giá TB: %{z:.1f} tr<extra></extra>",
        colorbar=dict(title="Triệu<br>VNĐ", thickness=12, len=0.75),
    ))
    fig_hm.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12),
        margin=dict(t=20, l=10, r=10, b=40),
        height=380,
        xaxis=dict(tickangle=-15, side="bottom"),
    )
    st.plotly_chart(fig_hm, use_container_width=True)
    st.caption("💡 Ô đậm hơn = giá cao hơn. Giúp phát hiện phân khúc nào ở quận nào đang đắt nhất.")
    st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# ═══════════════ TAB 2: DỰ BÁO THÔNG MINH ═══════════════
# ============================================================
elif "Dự báo" in menu:
    st.markdown("## 🔮 Dự báo thông minh")
    st.markdown("<p style='color:#64748B;font-size:0.88rem;margin-top:-0.5rem;margin-bottom:1.5rem;'>Nhập thông tin phòng · Nhận giá thị trường từ mô hình AI (Random Forest + SHAP)</p>", unsafe_allow_html=True)

    col_in, col_out = st.columns([0.42, 0.58], gap="large")

    # ═══════════════════════════════════════════════════════
    # INPUT PANEL
    # ═══════════════════════════════════════════════════════
    with col_in:
        st.markdown('<div class="hv-card">', unsafe_allow_html=True)
        st.markdown('<div class="hv-card-title">📋 Thông tin phòng</div>', unsafe_allow_html=True)

        quan_list = sorted(df[QUAN_COL].dropna().unique().tolist())
        loai_list = sorted(df[LOAI_COL].dropna().unique().tolist())

        quan       = st.selectbox("📍 Quận / Khu vực", quan_list,
                                   key="pred_quan")
        loai_phong = st.selectbox("🏠 Loại phòng", loai_list,
                                   key="pred_loai")

        c_dt, c_nt = st.columns(2)
        with c_dt:
            dien_tich = st.number_input("📐 Diện tích (m²)", 10, 300, 30, 5,
                                         key="pred_dt")
        with c_nt:
            noi_that = st.selectbox("🛋️ Nội thất",
                                     ["Full nội thất","Nội thất cơ bản","Không nội thất"],
                                     key="pred_nt")

        # ═══════════════════════════════════════════════════
        # ĐỊA CHỈ — GỢI Ý THEO QUẬN (dropdown động)
        # ═══════════════════════════════════════════════════
        quan_addrs = ADDRESSES_BY_QUAN.get(quan, [])
        addr_options = ["(Không chọn — dùng trung tâm quận)"] + quan_addrs + ["✏️ Nhập địa chỉ khác..."]

        addr_choice = st.selectbox(
            f"🗺️ Địa chỉ ({len(quan_addrs)} gợi ý tại {quan})",
            addr_options,
            key=f"pred_addr_{quan}",  # key gắn với quận → reset khi đổi quận
            help="Click để xem danh sách địa chỉ phổ biến trong quận này",
        )

        if addr_choice == "✏️ Nhập địa chỉ khác...":
            dia_chi = st.text_input("✏️ Nhập địa chỉ cụ thể",
                                     placeholder="Ví dụ: 50 Phạm Văn Đồng",
                                     key="pred_addr_custom")
        elif addr_choice == "(Không chọn — dùng trung tâm quận)":
            dia_chi = ""
        else:
            dia_chi = addr_choice

        st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)
        st.markdown("**⚡ Tiện ích**")
        t1, t2, t3 = st.columns(3)
        with t1:
            may_giat  = st.checkbox("🫧 Máy giặt")
            bep       = st.checkbox("🍳 Bếp riêng")
            ban_cong  = st.checkbox("🌿 Ban công")
        with t2:
            thang_may = st.checkbox("🛗 Thang máy")
            ho_boi    = st.checkbox("🏊 Hồ bơi")
            gym       = st.checkbox("💪 Gym")
        with t3:
            don_phong = st.checkbox("🧹 Dọn phòng")
            bao_ve    = st.checkbox("🔒 Bảo vệ")
            wifi      = st.checkbox("📶 WiFi", value=True)

        gia_ky_vong = st.number_input(
            "💭 Giá kỳ vọng (triệu, 0 = bỏ qua)",
            min_value=0.0, max_value=100.0, value=0.0, step=0.5,
            help="Nếu có mức giá đang tính, nhập vào để AI so sánh với giá thị trường")

        btn = st.button("🔮  Dự báo ngay", use_container_width=True, type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # OUTPUT PANEL
    # ═══════════════════════════════════════════════════════
    with col_out:
        if not btn:
            st.markdown("""
            <div class="hv-card" style="text-align:center;padding:3.5rem 2rem;">
                <div style="font-size:2.5rem;margin-bottom:0.75rem;">🔮</div>
                <div style="font-size:1rem;font-weight:600;color:#374151;">
                    Sẵn sàng dự báo</div>
                <div style="color:#94A3B8;font-size:0.85rem;margin-top:0.5rem;line-height:1.6;">
                    Điền thông tin bên trái và nhấn <b>"Dự báo ngay"</b><br>
                    AI sẽ ước tính giá thuê hợp lý theo thị trường
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            if BEST_MODEL is None:
                st.error("❌ Chưa có model. Kiểm tra thư mục `models/`")
            else:
                with st.spinner("Đang tính toán..."):
                    tien_ich = {
                        "may_giat":may_giat, "bep":bep, "ban_cong":ban_cong,
                        "thang_may":thang_may,"ho_boi":ho_boi,"gym":gym,
                        "don_phong":don_phong,"bao_ve":bao_ve,"wifi":wifi,
                    }
                    try:
                        X, lat, lon = build_X(quan, loai_phong, dien_tich,
                                               noi_that, tien_ich, dia_chi)
                        gia_tr = predict_price(X)

                        if gia_tr is None:
                            st.error("Không dự báo được.")
                        else:
                            lo, hi = round(gia_tr*0.9, 1), round(gia_tr*1.1, 1)

                            # So sánh với phòng cùng Quận + Loại (nhóm tham chiếu chặt chẽ hơn)
                            sub_q = df[(df[QUAN_COL]==quan) &
                                       (df[LOAI_COL]==loai_phong)][GIA_COL].dropna()
                            if len(sub_q) < 5:
                                # Fallback: toàn quận
                                sub_q = df[df[QUAN_COL]==quan][GIA_COL].dropna()
                                ref_label = f"TB quận {quan}"
                            else:
                                ref_label = f"TB {loai_phong} tại {quan}"
                            tb_q = (sub_q.mean() / 1e6) if len(sub_q) else gia_tr
                            diff = (gia_tr - tb_q) / tb_q * 100 if tb_q else 0

                            # Risk vs kỳ vọng (nếu có), nếu không dùng diff vs TB
                            if gia_ky_vong > 0:
                                gap_kv    = (gia_ky_vong - gia_tr) / gia_tr * 100
                                risk_score= min(abs(gap_kv), 100)
                            else:
                                gap_kv    = None
                                risk_score= min(abs(diff), 100)

                            risk_label = ("Thấp" if risk_score < 15
                                          else "Trung bình" if risk_score < 30
                                          else "Cao")

                            _, coord_src = get_coords(dia_chi, quan)
                            coord_note = {"street":"📍 Khớp tên đường",
                                          "district":"🏙️ Trung tâm quận",
                                          "default":"📌 Mặc định Đà Nẵng"}.get(coord_src,"")

                            # ── Hero result ──
                            st.markdown(f"""
                            <div class="result-hero">
                                <div class="result-label">GIÁ ĐỀ XUẤT</div>
                                <div class="result-price">{gia_tr:.1f}
                                    <span class="result-unit">triệu</span>
                                </div>
                                <div class="result-range">
                                    VNĐ / tháng &nbsp;·&nbsp;
                                    Dải giá an toàn: <b>{lo} – {hi} tr</b>
                                </div>
                            </div>""", unsafe_allow_html=True)

                            # ── 3 metrics ──
                            m1, m2, m3 = st.columns(3)
                            diff_arrow = "▲" if diff > 0 else "▼"
                            diff_color = "#059669" if diff > 0 else "#DC2626"
                            with m1:
                                st.markdown(f"""
                                <div class="hv-card" style="padding:0.9rem 1rem;text-align:center">
                                    <div class="kpi-label">So với tham chiếu</div>
                                    <div style="font-size:1.3rem;font-weight:700;
                                                color:{diff_color};">
                                        {diff_arrow} {abs(diff):.1f}%</div>
                                    <div class="kpi-sub">{ref_label}: {tb_q:.1f} tr</div>
                                </div>""", unsafe_allow_html=True)
                            with m2:
                                st.markdown(f"""
                                <div class="hv-card" style="padding:0.9rem 1rem;text-align:center">
                                    <div class="kpi-label">Vị trí GPS</div>
                                    <div style="font-size:0.85rem;font-weight:600;
                                                color:#1D4ED8;margin-top:8px">
                                        {coord_note}</div>
                                    <div class="kpi-sub">{lat:.3f}, {lon:.3f}</div>
                                </div>""", unsafe_allow_html=True)
                            with m3:
                                st.markdown(f"""
                                <div class="hv-card" style="padding:0.9rem 1rem;text-align:center">
                                    <div class="kpi-label">Mức rủi ro</div>
                                    <div style="margin-top:10px">{badge(risk_label)}</div>
                                </div>""", unsafe_allow_html=True)

                            st.markdown("<div style='height:0.5rem'></div>",
                                        unsafe_allow_html=True)

                            # ── Cảnh báo kỳ vọng ──
                            if gap_kv is not None:
                                if gap_kv > 20:
                                    st.error(f"⚠️ **Cảnh báo:** Giá kỳ vọng ({gia_ky_vong:.1f} tr) cao hơn thị trường **{gap_kv:.1f}%** — nguy cơ khó cho thuê.")
                                elif gap_kv < -20:
                                    st.warning(f"💡 Giá kỳ vọng ({gia_ky_vong:.1f} tr) thấp hơn thị trường {abs(gap_kv):.1f}% — có thể tăng thêm để tối ưu doanh thu.")
                                else:
                                    st.success(f"✅ Giá kỳ vọng ({gia_ky_vong:.1f} tr) phù hợp, chênh lệch chỉ {abs(gap_kv):.1f}% so với thị trường.")

                            # ── SHAP ──
                            shap_vals = compute_shap(X)
                            if shap_vals:
                                st.markdown('<div class="hv-card">', unsafe_allow_html=True)
                                st.markdown('<div class="hv-card-title">🎯 Yếu tố tác động mạnh nhất</div>', unsafe_allow_html=True)
                                for feat, sv, pct in shap_vals:
                                    clean_name = (feat
                                        .replace("Loại phòng (Room)_","Loại phòng: ")
                                        .replace("Quận_","Quận: ")
                                        .replace("Mức_nội_thất_","Nội thất: ")
                                        .replace("Có_","Có ")
                                        .replace("_"," ").strip())
                                    is_pos = sv >= 0
                                    direction = "Giúp tăng giá" if is_pos else "Kéo giảm giá"
                                    fill_cls  = "shap-fill-pos" if is_pos else "shap-fill-neg"
                                    dir_cls   = "shap-pos" if is_pos else "shap-neg"
                                    st.markdown(f"""
                                    <div class="shap-item">
                                        <div class="shap-feature-name">{clean_name}</div>
                                        <div class="shap-track">
                                            <div class="{fill_cls}"
                                                 style="width:{int(pct*100)}%"></div>
                                        </div>
                                        <div class="shap-direction {dir_cls}">
                                            {"▲" if is_pos else "▼"} {direction}
                                        </div>
                                    </div>""", unsafe_allow_html=True)
                                st.markdown('</div>', unsafe_allow_html=True)

                            # ── Folium map ──
                            try:
                                import folium
                                from streamlit_folium import st_folium
                                st.markdown('<div class="hv-card">', unsafe_allow_html=True)
                                st.markdown('<div class="hv-card-title">🗺️ Vị trí ước tính</div>', unsafe_allow_html=True)
                                m_map = folium.Map(
                                    location=[lat, lon], zoom_start=15,
                                    tiles="CartoDB Positron",
                                )
                                folium.Marker(
                                    [lat, lon],
                                    tooltip=f"{quan} · {gia_tr:.1f} triệu",
                                    icon=folium.Icon(color="blue", icon="home",
                                                     prefix="fa"),
                                ).add_to(m_map)
                                folium.Circle(
                                    [lat, lon], radius=400,
                                    color="#3B82F6", fill=True,
                                    fill_opacity=0.12, weight=1.5,
                                ).add_to(m_map)
                                st_folium(m_map, height=240,
                                          use_container_width=True)
                                st.markdown('</div>', unsafe_allow_html=True)
                            except ImportError:
                                pass

                            # ── Histogram vị trí giá ──
                            st.markdown('<div class="hv-card">', unsafe_allow_html=True)
                            st.markdown('<div class="hv-card-title">📊 Vị trí dự báo trong phân phối giá</div>', unsafe_allow_html=True)
                            vals_q = (sub_q / 1e6).dropna()
                            fig_h = go.Figure()
                            fig_h.add_trace(go.Histogram(
                                x=vals_q, nbinsx=30,
                                marker_color="#BFDBFE",
                                marker_line_color="#3B82F6",
                                marker_line_width=0.5,
                                name="Phân phối",
                            ))
                            fig_h.add_vline(
                                x=gia_tr, line_dash="dash",
                                line_color="#DC2626", line_width=2.5,
                                annotation_text=f"Dự báo: {gia_tr:.1f} tr",
                                annotation_font=dict(color="#DC2626", size=11),
                            )
                            fig_h.add_vline(
                                x=tb_q, line_dash="dot",
                                line_color="#D97706", line_width=1.5,
                                annotation_text=f"TB: {tb_q:.1f} tr",
                                annotation_font=dict(color="#D97706", size=11),
                                annotation_position="top left",
                            )
                            if gia_ky_vong > 0:
                                fig_h.add_vline(
                                    x=gia_ky_vong, line_dash="solid",
                                    line_color="#059669", line_width=2,
                                    annotation_text=f"Kỳ vọng: {gia_ky_vong:.1f} tr",
                                    annotation_font=dict(color="#059669", size=11),
                                    annotation_position="bottom right",
                                )
                            chart_style(fig_h, 220)
                            fig_h.update_layout(
                                xaxis_title="Giá (triệu VNĐ / tháng)",
                                yaxis_title="Số phòng", showlegend=False)
                            st.plotly_chart(fig_h, use_container_width=True)
                            st.caption(f"📍 Dựa trên {len(sub_q):,} phòng cùng Quận & Loại phòng")
                            st.markdown('</div>', unsafe_allow_html=True)

                    except Exception as err:
                        st.error(f"Lỗi khi dự báo: {err}")
                        import traceback
                        st.caption(traceback.format_exc())


# ============================================================
# FOOTER
# ============================================================
st.markdown("""
<div style="text-align:center;padding:2rem 0 1rem;
            border-top:1px solid #E2E8F0;
            color:#94A3B8;font-size:0.76rem;font-weight:400;
            letter-spacing:0.02em;">
    © 2025 <b style="color:#64748B;font-weight:600;">Haviland</b>
    &nbsp;·&nbsp; Hệ thống Dự báo & Quản trị rủi ro BĐS Đà Nẵng
    &nbsp;·&nbsp; Powered by Machine Learning
</div>""", unsafe_allow_html=True)

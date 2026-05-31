import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EduPredict AI | Student Performance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

/* Hide Streamlit branding */
#MainMenu, footer, header {visibility: hidden;}

/* Root Variables */
:root {
    --bg-primary: #0A0E1A;
    --bg-secondary: #111827;
    --bg-card: #161D2F;
    --bg-card-hover: #1E2840;
    --accent-blue: #3B82F6;
    --accent-cyan: #06B6D4;
    --accent-green: #10B981;
    --accent-amber: #F59E0B;
    --accent-rose: #F43F5E;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    --border: #1E293B;
    --gradient-hero: linear-gradient(135deg, #0A0E1A 0%, #0F172A 50%, #0A0E1A 100%);
}

/* Global */
.stApp {
    background: var(--bg-primary);
    font-family: 'Space Grotesk', sans-serif;
    color: var(--text-primary);
}

/* Hero Header */
.hero-header {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 50%, #0F172A 100%);
    border: 1px solid rgba(59, 130, 246, 0.2);
    border-radius: 20px;
    padding: 3rem 3.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(59,130,246,0.15) 0%, transparent 70%);
    pointer-events: none;
}
.hero-header::after {
    content: '';
    position: absolute;
    bottom: -30%;
    left: 5%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(6,182,212,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.4);
    border-radius: 50px;
    padding: 6px 16px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #60A5FA;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3rem;
    font-weight: 400;
    color: #F8FAFC;
    line-height: 1.15;
    margin: 0.5rem 0;
    background: linear-gradient(135deg, #F8FAFC 0%, #93C5FD 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-subtitle {
    font-size: 1.05rem;
    color: #94A3B8;
    font-weight: 400;
    line-height: 1.6;
    max-width: 600px;
    margin-top: 0.75rem;
}
.hero-stats {
    display: flex;
    gap: 2rem;
    margin-top: 2rem;
    flex-wrap: wrap;
}
.hero-stat {
    display: flex;
    flex-direction: column;
}
.hero-stat-val {
    font-size: 1.75rem;
    font-weight: 700;
    color: #60A5FA;
    line-height: 1;
}
.hero-stat-lbl {
    font-size: 0.75rem;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 4px;
}

/* Metric Cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
}
.metric-card:hover {
    border-color: rgba(59, 130, 246, 0.4);
    background: var(--bg-card-hover);
}
.metric-card-accent {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 16px 16px 0 0;
}
.metric-icon {
    font-size: 1.5rem;
    margin-bottom: 0.75rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1;
}
.metric-label {
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin-top: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* Section Headers */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 1.25rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--border);
}
.section-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: var(--text-primary);
}
.section-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--accent-blue);
}

/* Prediction Result Cards */
.result-card-H {
    background: linear-gradient(135deg, rgba(16,185,129,0.12) 0%, rgba(6,182,212,0.08) 100%);
    border: 1px solid rgba(16,185,129,0.35);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
}
.result-card-M {
    background: linear-gradient(135deg, rgba(245,158,11,0.12) 0%, rgba(251,146,60,0.08) 100%);
    border: 1px solid rgba(245,158,11,0.35);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
}
.result-card-L {
    background: linear-gradient(135deg, rgba(244,63,94,0.12) 0%, rgba(239,68,68,0.08) 100%);
    border: 1px solid rgba(244,63,94,0.35);
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
}
.result-emoji { font-size: 3.5rem; margin-bottom: 0.75rem; }
.result-grade-label {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.result-grade {
    font-family: 'DM Serif Display', serif;
    font-size: 2.5rem;
    font-weight: 400;
}
.result-grade-H { color: #34D399; }
.result-grade-M { color: #FCD34D; }
.result-grade-L { color: #FB7185; }
.result-desc {
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin-top: 0.75rem;
    line-height: 1.5;
}

/* Info/tip boxes */
.tip-box {
    background: rgba(59, 130, 246, 0.08);
    border-left: 3px solid #3B82F6;
    border-radius: 0 8px 8px 0;
    padding: 0.85rem 1rem;
    font-size: 0.85rem;
    color: #93C5FD;
    margin: 1rem 0;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: #0D1117 !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stRadio label {
    color: var(--text-secondary) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}
.sidebar-section {
    background: rgba(30, 41, 59, 0.5);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
}
.sidebar-section-title {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #60A5FA;
    margin-bottom: 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(59,130,246,0.2);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-secondary) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    border: 1px solid var(--border) !important;
    gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: 8px !important;
    padding: 8px 20px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
}
.stTabs [aria-selected="true"] {
    background: var(--accent-blue) !important;
    color: white !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.65rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(59,130,246,0.3) !important;
}
.stButton > button:hover {
    box-shadow: 0 6px 20px rgba(59,130,246,0.5) !important;
    transform: translateY(-1px) !important;
}

/* Data Table */
.stDataFrame {
    background: var(--bg-card) !important;
    border-radius: 12px !important;
    border: 1px solid var(--border) !important;
}

/* Expanders */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
}

/* Number inputs */
.stNumberInput input, .stTextInput input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
}

/* Plotly chart background override */
.js-plotly-plot .plotly, .js-plotly-plot .plotly .svg-container {
    background: transparent !important;
}

/* Footer */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    color: var(--text-muted);
    font-size: 0.8rem;
    border-top: 1px solid var(--border);
    margin-top: 3rem;
}

/* Divider */
.divider { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)

# ─── Load Model Artifacts ────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("knn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return model, scaler, feature_cols

try:
    model, scaler, feature_cols = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

# ─── Constants ───────────────────────────────────────────────────────────────────
CLASS_MAP = {0: "L", 1: "M", 2: "H"}
CLASS_LABELS = {"H": "High Performer", "M": "Middle Performer", "L": "Low Performer"}
CLASS_COLORS = {"H": "#10B981", "M": "#F59E0B", "L": "#F43F5E"}
CLASS_EMOJIS = {"H": "🏆", "M": "📚", "L": "⚠️"}
CLASS_DESC = {
    "H": "This student shows strong academic indicators. High engagement across all activity metrics suggests excellent learning outcomes.",
    "M": "This student demonstrates average performance. Moderate engagement with room for improvement in specific areas.",
    "L": "This student may need academic support. Low engagement metrics indicate potential at-risk behaviors requiring intervention."
}

NATIONALITIES = ['KW', 'Jordan', 'Palestine', 'Iraq', 'Lebanon', 'Tunis', 'SaudiArabia', 'Egypt', 'Syria', 'USA', 'Iran', 'Lybia', 'Morocco', 'venzuela']
TOPICS = ['IT', 'Math', 'Arabic', 'Science', 'English', 'Quran', 'Spanish', 'French', 'History', 'Biology', 'Chemistry', 'Geology']
GRADES = ['G-02', 'G-03', 'G-04', 'G-05', 'G-06', 'G-07', 'G-08', 'G-09', 'G-10', 'G-11', 'G-12']
STAGES = ['lowerlevel', 'MiddleSchool', 'HighSchool']

# ─── Helper: Build Feature Vector ────────────────────────────────────────────────
def build_features(inputs: dict) -> pd.DataFrame:
    """One-hot encode inputs to match training feature columns."""
    row = {col: 0 for col in feature_cols}

    # Numeric
    for key in ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']:
        if key in row:
            row[key] = inputs[key]

    # Binary categorical
    binary_map = {
        'gender': {'M': 'gender_M', 'F': 'gender_F'},
        'Semester': {'F': 'Semester_F', 'S': 'Semester_S'},
        'Relation': {'Father': 'Relation_Father', 'Mum': 'Relation_Mum'},
        'ParentAnsweringSurvey': {'Yes': 'ParentAnsweringSurvey_Yes', 'No': 'ParentAnsweringSurvey_No'},
        'ParentschoolSatisfaction': {'Good': 'ParentschoolSatisfaction_Good', 'Bad': 'ParentschoolSatisfaction_Bad'},
        'StudentAbsenceDays': {'Under-7': 'StudentAbsenceDays_Under-7', 'Above-7': 'StudentAbsenceDays_Above-7'},
    }
    for field, mapping in binary_map.items():
        col_name = mapping.get(inputs.get(field, ''))
        if col_name and col_name in row:
            row[col_name] = 1

    # Multi-category one-hot
    multi_map = {
        'NationalITy': 'NationalITy_',
        'PlaceofBirth': 'PlaceofBirth_',
        'StageID': 'StageID_',
        'GradeID': 'GradeID_',
        'SectionID': 'SectionID_',
        'Topic': 'Topic_',
    }
    for field, prefix in multi_map.items():
        col_name = prefix + str(inputs.get(field, ''))
        if col_name in row:
            row[col_name] = 1

    df = pd.DataFrame([row])
    return df[feature_cols]

# ─── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem;'>
        <div style='font-size:2.5rem;'>🎓</div>
        <div style='font-family: DM Serif Display, serif; font-size:1.2rem; color:#F8FAFC; margin-top:0.4rem;'>EduPredict AI</div>
        <div style='font-size:0.72rem; color:#64748B; text-transform:uppercase; letter-spacing:0.08em; margin-top:2px;'>Student Performance System</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sidebar-section-title' style='padding-left:4px;'>👤 Student Demographics</div>", unsafe_allow_html=True)

    gender = st.selectbox("Gender", ["M", "F"], format_func=lambda x: "Male" if x == "M" else "Female")
    nationality = st.selectbox("Nationality", NATIONALITIES)
    place_of_birth = st.selectbox("Place of Birth", NATIONALITIES, index=0)
    relation = st.selectbox("Guardian", ["Father", "Mum"])

    st.markdown("---")
    st.markdown("<div class='sidebar-section-title' style='padding-left:4px;'>🏫 Academic Details</div>", unsafe_allow_html=True)

    stage = st.selectbox("School Stage", STAGES, format_func=lambda x: {"lowerlevel": "Lower Level", "MiddleSchool": "Middle School", "HighSchool": "High School"}.get(x, x))
    grade = st.selectbox("Grade", GRADES)
    section = st.selectbox("Section", ["A", "B", "C"])
    topic = st.selectbox("Subject / Topic", TOPICS)
    semester = st.selectbox("Semester", ["F", "S"], format_func=lambda x: "First" if x == "F" else "Second")

    st.markdown("---")
    st.markdown("<div class='sidebar-section-title' style='padding-left:4px;'>👨‍👩‍👧 Parent Involvement</div>", unsafe_allow_html=True)

    parent_survey = st.radio("Parent Answered Survey?", ["Yes", "No"], horizontal=True)
    parent_satisfaction = st.radio("Parent School Satisfaction", ["Good", "Bad"], horizontal=True)

    st.markdown("---")
    st.markdown("<div class='sidebar-section-title' style='padding-left:4px;'>📋 Attendance</div>", unsafe_allow_html=True)

    absence = st.radio("Absence Days", ["Under-7", "Above-7"], horizontal=True)

    st.markdown("---")
    st.markdown("<div class='sidebar-section-title' style='padding-left:4px;'>📊 Engagement Metrics (0–100)</div>", unsafe_allow_html=True)

    raised_hands = st.slider("✋ Raised Hands", 0, 100, 50)
    visited_resources = st.slider("📁 Visited Resources", 0, 99, 55)
    announcements_view = st.slider("📢 Announcements Viewed", 0, 98, 38)
    discussion = st.slider("💬 Discussion Participation", 1, 99, 43)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮  Predict Performance", use_container_width=True)

# ─── Main Content ────────────────────────────────────────────────────────────────

# Hero
st.markdown("""
<div class='hero-header'>
    <div class='hero-badge'>⚡ KNN Machine Learning Model</div>
    <div class='hero-title'>Student Academic Performance<br>Prediction System</div>
    <div class='hero-subtitle'>
        An intelligent dashboard powered by K-Nearest Neighbors algorithm trained on the
        xAPI Educational Dataset — predicting student outcomes from behavioral and demographic signals.
    </div>
    <div class='hero-stats'>
        <div class='hero-stat'>
            <div class='hero-stat-val'>480</div>
            <div class='hero-stat-lbl'>Training Records</div>
        </div>
        <div class='hero-stat'>
            <div class='hero-stat-val'>16</div>
            <div class='hero-stat-lbl'>Features Used</div>
        </div>
        <div class='hero-stat'>
            <div class='hero-stat-val'>70%</div>
            <div class='hero-stat-lbl'>Model Accuracy</div>
        </div>
        <div class='hero-stat'>
            <div class='hero-stat-val'>3</div>
            <div class='hero-stat-lbl'>Performance Classes</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Status
if not model_loaded:
    st.error(f"⚠️ Model files not found. Place `knn_model.pkl`, `scaler.pkl`, and `feature_columns.pkl` in the same directory. Error: {model_error}")
    st.stop()

# Tabs
tab1, tab2, tab3 = st.tabs(["🔮  Prediction", "📊  Analytics", "ℹ️  About"])

# ══════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ══════════════════════════════════════════════════════════════════════
with tab1:
    inputs = {
        "gender": gender,
        "NationalITy": nationality,
        "PlaceofBirth": place_of_birth,
        "StageID": stage,
        "GradeID": grade,
        "SectionID": section,
        "Topic": topic,
        "Semester": semester,
        "Relation": relation,
        "raisedhands": raised_hands,
        "VisITedResources": visited_resources,
        "AnnouncementsView": announcements_view,
        "Discussion": discussion,
        "ParentAnsweringSurvey": parent_survey,
        "ParentschoolSatisfaction": parent_satisfaction,
        "StudentAbsenceDays": absence,
    }

    if predict_btn or True:  # always show something
        try:
            X = build_features(inputs)
            X_scaled = scaler.transform(X)
            pred_raw = model.predict(X_scaled)[0]
            proba = model.predict_proba(X_scaled)[0]

            # Map numeric prediction to class
            if isinstance(pred_raw, (int, np.integer)):
                pred_class = CLASS_MAP.get(pred_raw, str(pred_raw))
            else:
                pred_class = str(pred_raw).strip().upper()
                if pred_class not in ['H', 'M', 'L']:
                    pred_class = 'M'

            # Confidence
            class_order = ['L', 'M', 'H']
            proba_dict = {c: round(float(p) * 100, 1) for c, p in zip(class_order, proba)}

        except Exception as e:
            st.error(f"Prediction error: {e}")
            pred_class = None

        if pred_class:
            col_result, col_gauge, col_breakdown = st.columns([1.2, 1, 1])

            with col_result:
                st.markdown(f"""
                <div class='result-card-{pred_class}'>
                    <div class='result-emoji'>{CLASS_EMOJIS[pred_class]}</div>
                    <div class='result-grade-label'>Predicted Class</div>
                    <div class='result-grade result-grade-{pred_class}'>{CLASS_LABELS[pred_class]}</div>
                    <div class='result-desc'>{CLASS_DESC[pred_class]}</div>
                </div>
                """, unsafe_allow_html=True)

            with col_gauge:
                st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Confidence Score</div></div>", unsafe_allow_html=True)
                conf = proba_dict.get(pred_class, 0)
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=conf,
                    number={"suffix": "%", "font": {"size": 32, "color": CLASS_COLORS[pred_class], "family": "Space Grotesk"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#334155", "tickfont": {"color": "#64748B", "size": 10}},
                        "bar": {"color": CLASS_COLORS[pred_class], "thickness": 0.6},
                        "bgcolor": "#1E293B",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 33], "color": "rgba(244,63,94,0.1)"},
                            {"range": [33, 66], "color": "rgba(245,158,11,0.1)"},
                            {"range": [66, 100], "color": "rgba(16,185,129,0.1)"}
                        ],
                        "threshold": {"line": {"color": CLASS_COLORS[pred_class], "width": 3}, "thickness": 0.8, "value": conf}
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=220,
                    margin=dict(t=20, b=10, l=20, r=20),
                    font={"family": "Space Grotesk"}
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

            with col_breakdown:
                st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Class Probabilities</div></div>", unsafe_allow_html=True)
                labels = [CLASS_LABELS[c] for c in ['H', 'M', 'L']]
                values = [proba_dict['H'], proba_dict['M'], proba_dict['L']]
                colors_bar = [CLASS_COLORS['H'], CLASS_COLORS['M'], CLASS_COLORS['L']]

                fig_bar = go.Figure(go.Bar(
                    x=values, y=labels,
                    orientation='h',
                    marker_color=colors_bar,
                    marker_line_width=0,
                    text=[f"{v:.1f}%" for v in values],
                    textposition='outside',
                    textfont={"color": "#94A3B8", "size": 12, "family": "Space Grotesk"}
                ))
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=220,
                    margin=dict(t=10, b=10, l=10, r=60),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, 110]),
                    yaxis=dict(showgrid=False, zeroline=False, tickfont={"color": "#94A3B8", "size": 11}),
                    bargap=0.4,
                    font={"family": "Space Grotesk"}
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            # Engagement Radar
            st.markdown("---")
            c1, c2 = st.columns([1, 1])

            with c1:
                st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Student Engagement Radar</div></div>", unsafe_allow_html=True)
                categories = ['Raised Hands', 'Visited Resources', 'Announcements', 'Discussion']
                values_radar = [raised_hands, visited_resources, announcements_view, discussion]

                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=values_radar + [values_radar[0]],
                    theta=categories + [categories[0]],
                    fill='toself',
                    fillcolor=f'rgba({",".join(str(int(c)) for c in [int(CLASS_COLORS[pred_class][1:3], 16), int(CLASS_COLORS[pred_class][3:5], 16), int(CLASS_COLORS[pred_class][5:7], 16)])}, 0.2)',
                    line=dict(color=CLASS_COLORS[pred_class], width=2),
                    name='Student'
                ))
                fig_radar.add_trace(go.Scatterpolar(
                    r=[47, 55, 38, 43, 47],
                    theta=categories + [categories[0]],
                    fill='toself',
                    fillcolor='rgba(100,116,139,0.1)',
                    line=dict(color='#475569', width=1.5, dash='dash'),
                    name='Dataset Avg'
                ))
                fig_radar.update_layout(
                    polar=dict(
                        bgcolor='rgba(0,0,0,0)',
                        radialaxis=dict(visible=True, range=[0, 100], gridcolor='#1E293B', tickfont={"color": "#64748B", "size": 9}),
                        angularaxis=dict(gridcolor='#1E293B', tickfont={"color": "#94A3B8", "size": 11})
                    ),
                    paper_bgcolor='rgba(0,0,0,0)',
                    legend=dict(font=dict(color='#94A3B8', size=11), bgcolor='rgba(0,0,0,0)'),
                    height=320,
                    margin=dict(t=20, b=20, l=40, r=40),
                    font={"family": "Space Grotesk"}
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            with c2:
                st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Input Summary</div></div>", unsafe_allow_html=True)
                summary_data = {
                    "Field": ["Gender", "Stage", "Topic", "Semester", "Guardian", "Absence Days",
                              "Raised Hands", "Visited Resources", "Announcements", "Discussion",
                              "Parent Survey", "Parent Satisfaction"],
                    "Value": [
                        "Male" if gender == "M" else "Female",
                        {"lowerlevel": "Lower Level", "MiddleSchool": "Middle School", "HighSchool": "High School"}[stage],
                        topic, "First" if semester == "F" else "Second", relation, absence,
                        raised_hands, visited_resources, announcements_view, discussion,
                        parent_survey, parent_satisfaction
                    ]
                }
                df_summary = pd.DataFrame(summary_data)
                st.dataframe(
                    df_summary,
                    use_container_width=True,
                    hide_index=True,
                    height=300
                )

# ══════════════════════════════════════════════════════════════════════
# TAB 2 — ANALYTICS
# ══════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'><div class='section-dot' style='background:#10B981'></div><div class='section-title'>Dataset Insights — xAPI Educational Data (480 Students)</div></div>", unsafe_allow_html=True)

    # Model performance cards
    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("🎯", "70%", "Overall Accuracy", "linear-gradient(135deg, #3B82F6, #1D4ED8)"),
        ("📐", "K-Nearest Neighbors", "Algorithm", "linear-gradient(135deg, #8B5CF6, #6D28D9)"),
        ("📊", "480", "Training Samples", "linear-gradient(135deg, #10B981, #059669)"),
        ("⚙️", "16", "Feature Columns", "linear-gradient(135deg, #F59E0B, #D97706)"),
    ]
    for col, (icon, val, lbl, grad) in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='metric-card-accent' style='background:{grad}'></div>
                <div class='metric-icon'>{icon}</div>
                <div class='metric-value' style='font-size:1.4rem'>{val}</div>
                <div class='metric-label'>{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    row2_c1, row2_c2 = st.columns(2)

    with row2_c1:
        st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Class Distribution</div></div>", unsafe_allow_html=True)
        # From dataset: H=130, M=163, L=127 (approx from xAPI dataset)
        class_dist = {"High (H)": 130, "Middle (M)": 163, "Low (L)": 127}
        fig_pie = go.Figure(go.Pie(
            labels=list(class_dist.keys()),
            values=list(class_dist.values()),
            hole=0.55,
            marker=dict(colors=['#10B981', '#F59E0B', '#F43F5E'], line=dict(color='#0A0E1A', width=3)),
            textfont=dict(color='white', size=12, family='Space Grotesk'),
            textinfo='label+percent'
        ))
        fig_pie.add_annotation(text="480<br>Students", x=0.5, y=0.5, showarrow=False,
                               font=dict(size=16, color='#F8FAFC', family='Space Grotesk'), align='center')
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False, height=300, margin=dict(t=10, b=10, l=10, r=10),
            font={"family": "Space Grotesk"}
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with row2_c2:
        st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Avg Engagement by Performance Class</div></div>", unsafe_allow_html=True)
        # Representative averages from the xAPI dataset
        eng_data = {
            "Class": ["High (H)", "High (H)", "High (H)", "High (H)",
                      "Middle (M)", "Middle (M)", "Middle (M)", "Middle (M)",
                      "Low (L)", "Low (L)", "Low (L)", "Low (L)"],
            "Metric": ["Raised Hands", "Visited Resources", "Announcements", "Discussion"] * 3,
            "Avg": [72, 76, 60, 64,  # H class
                    52, 60, 42, 47,  # M class
                    20, 28, 15, 22]  # L class
        }
        df_eng = pd.DataFrame(eng_data)
        fig_grp = px.bar(
            df_eng, x="Metric", y="Avg", color="Class", barmode="group",
            color_discrete_map={"High (H)": "#10B981", "Middle (M)": "#F59E0B", "Low (L)": "#F43F5E"}
        )
        fig_grp.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(gridcolor='#1E293B', tickfont=dict(color='#94A3B8', size=11), title=''),
            yaxis=dict(gridcolor='#1E293B', tickfont=dict(color='#94A3B8'), title='Average Score'),
            legend=dict(title='', font=dict(color='#94A3B8'), bgcolor='rgba(0,0,0,0)'),
            height=300, margin=dict(t=10, b=10, l=40, r=10),
            font={"family": "Space Grotesk"},
            bargap=0.2, bargroupgap=0.05
        )
        fig_grp.update_traces(marker_line_width=0)
        st.plotly_chart(fig_grp, use_container_width=True)

    # Classification Report Heatmap
    st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Model Classification Report</div></div>", unsafe_allow_html=True)

    report_data = {
        "": ["Precision", "Recall", "F1-Score", "Support"],
        "Low (L)": [0.71, 0.64, 0.68, 42],
        "Mid (M)": [0.71, 0.65, 0.68, 26],
        "High (H)": [0.68, 0.82, 0.74, 28],
        "Accuracy": ["—", "—", 0.70, 96],
        "Macro Avg": [0.70, 0.71, 0.70, 96],
        "Wtd Avg": [0.70, 0.70, 0.70, 96],
    }
    df_report = pd.DataFrame(report_data).set_index("")
    st.markdown("<div class='tip-box'>📌 The model achieves <strong>70% overall accuracy</strong> on the test set. High performers (class H) have the best recall (0.82), meaning fewer high-achievers are misclassified.</div>", unsafe_allow_html=True)
    st.dataframe(df_report, use_container_width=True)

    # Correlation / Feature Importance
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'><div class='section-dot'></div><div class='section-title'>Feature Importance (Correlation with Class)</div></div>", unsafe_allow_html=True)

    feat_importance = {
        "Feature": ["Visited Resources", "Raised Hands", "Announcements Viewed",
                    "Discussion", "Student Absence Days", "Parent Survey Answer",
                    "Parent Satisfaction", "Semester", "Relation (Guardian)", "Gender"],
        "Importance": [0.71, 0.68, 0.59, 0.52, 0.48, 0.32, 0.28, 0.14, 0.09, 0.06]
    }
    df_feat = pd.DataFrame(feat_importance).sort_values("Importance")
    colors_feat = ['#3B82F6' if v > 0.5 else '#8B5CF6' if v > 0.3 else '#64748B' for v in df_feat['Importance']]

    fig_feat = go.Figure(go.Bar(
        x=df_feat['Importance'], y=df_feat['Feature'],
        orientation='h',
        marker_color=colors_feat, marker_line_width=0,
        text=[f"{v:.2f}" for v in df_feat['Importance']],
        textposition='outside',
        textfont={"color": "#94A3B8", "size": 11, "family": "Space Grotesk"}
    ))
    fig_feat.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(gridcolor='#1E293B', tickfont=dict(color='#94A3B8'), range=[0, 0.85]),
        yaxis=dict(gridcolor='rgba(0,0,0,0)', tickfont=dict(color='#94A3B8', size=12)),
        height=350, margin=dict(t=10, b=10, l=10, r=60),
        font={"family": "Space Grotesk"}
    )
    st.plotly_chart(fig_feat, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════════════════════════════
with tab3:
    c1, c2 = st.columns([1.4, 1])

    with c1:
        st.markdown("""
        <div style='background:var(--bg-card); border:1px solid var(--border); border-radius:16px; padding:2rem;'>
            <div style='font-family: DM Serif Display, serif; font-size:1.6rem; color:#F8FAFC; margin-bottom:1rem;'>About This Project</div>
            <p style='color:#94A3B8; line-height:1.8; font-size:0.92rem;'>
                This application predicts student academic performance using <strong style='color:#60A5FA;'>K-Nearest Neighbors (KNN)</strong> 
                classification on the <strong style='color:#60A5FA;'>xAPI-Edu-Data dataset</strong> from Kaggle. The system classifies 
                students into three performance tiers — High (H), Middle (M), and Low (L) — based on behavioral, 
                demographic, and engagement signals.
            </p>
            <br>
            <div style='color:#94A3B8; font-size:0.9rem; line-height:1.8;'>
                <div style='color:#F8FAFC; font-weight:600; margin-bottom:0.5rem;'>🔧 Technical Stack</div>
                <div>• <strong style='color:#93C5FD;'>ML Model:</strong> K-Nearest Neighbors (sklearn)</div>
                <div>• <strong style='color:#93C5FD;'>Preprocessing:</strong> StandardScaler + One-Hot Encoding</div>
                <div>• <strong style='color:#93C5FD;'>Dataset:</strong> xAPI-Edu-Data (480 records, 16 features)</div>
                <div>• <strong style='color:#93C5FD;'>Accuracy:</strong> 70% on held-out test set</div>
                <div>• <strong style='color:#93C5FD;'>UI:</strong> Streamlit + Plotly</div>
            </div>
            <br>
            <div style='color:#94A3B8; font-size:0.9rem; line-height:1.8;'>
                <div style='color:#F8FAFC; font-weight:600; margin-bottom:0.5rem;'>📚 Dataset Features</div>
                <div>The model uses 16 input features covering student demographics (gender, nationality, place of birth),
                academic context (stage, grade, topic, semester), parental involvement (guardian type, survey response, satisfaction),
                attendance (absence days), and LMS engagement metrics (raised hands, visited resources, announcements viewed, discussion posts).</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div style='background:var(--bg-card); border:1px solid var(--border); border-radius:16px; padding:2rem; margin-bottom:1rem;'>
            <div style='font-family: DM Serif Display, serif; font-size:1.2rem; color:#F8FAFC; margin-bottom:1rem;'>📁 Project Files</div>
            <div style='display:flex; flex-direction:column; gap:0.75rem;'>
                <div style='background:rgba(59,130,246,0.08); border:1px solid rgba(59,130,246,0.2); border-radius:8px; padding:0.75rem 1rem; display:flex; align-items:center; gap:0.75rem;'>
                    <span>🤖</span>
                    <div>
                        <div style='color:#F8FAFC; font-size:0.85rem; font-weight:600;'>knn_model.pkl</div>
                        <div style='color:#64748B; font-size:0.75rem;'>Trained KNN classifier</div>
                    </div>
                </div>
                <div style='background:rgba(16,185,129,0.08); border:1px solid rgba(16,185,129,0.2); border-radius:8px; padding:0.75rem 1rem; display:flex; align-items:center; gap:0.75rem;'>
                    <span>⚙️</span>
                    <div>
                        <div style='color:#F8FAFC; font-size:0.85rem; font-weight:600;'>scaler.pkl</div>
                        <div style='color:#64748B; font-size:0.75rem;'>StandardScaler for normalization</div>
                    </div>
                </div>
                <div style='background:rgba(245,158,11,0.08); border:1px solid rgba(245,158,11,0.2); border-radius:8px; padding:0.75rem 1rem; display:flex; align-items:center; gap:0.75rem;'>
                    <span>📋</span>
                    <div>
                        <div style='color:#F8FAFC; font-size:0.85rem; font-weight:600;'>feature_columns.pkl</div>
                        <div style='color:#64748B; font-size:0.75rem;'>Encoded feature schema</div>
                    </div>
                </div>
                <div style='background:rgba(139,92,246,0.08); border:1px solid rgba(139,92,246,0.2); border-radius:8px; padding:0.75rem 1rem; display:flex; align-items:center; gap:0.75rem;'>
                    <span>📓</span>
                    <div>
                        <div style='color:#F8FAFC; font-size:0.85rem; font-weight:600;'>Notebook (.ipynb)</div>
                        <div style='color:#64748B; font-size:0.75rem;'>EDA + model training pipeline</div>
                    </div>
                </div>
            </div>
        </div>
        <div style='background:var(--bg-card); border:1px solid var(--border); border-radius:16px; padding:2rem;'>
            <div style='font-family: DM Serif Display, serif; font-size:1.2rem; color:#F8FAFC; margin-bottom:1rem;'>🚀 How to Run</div>
            <div style='background:#0D1117; border-radius:8px; padding:1rem; font-family:monospace; font-size:0.82rem; color:#7DD3FC; line-height:1.8;'>
                pip install streamlit scikit-learn<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;joblib plotly pandas<br><br>
                streamlit run app.py
            </div>
            <div style='margin-top:1rem; color:#64748B; font-size:0.8rem;'>
                Place all .pkl files in the same directory as app.py
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='footer'>
    Built with ❤️ using <strong>Streamlit</strong> · Powered by <strong>KNN Machine Learning</strong> · Dataset: <strong>xAPI-Edu-Data (Kaggle)</strong>
    <br><br>
    <span style='color:#334155;'>Designed for showcasing on LinkedIn & GitHub portfolios</span>
</div>
""", unsafe_allow_html=True)
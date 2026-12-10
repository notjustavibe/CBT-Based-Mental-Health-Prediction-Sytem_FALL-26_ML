"""
MindCheck - Streamlit app
=========================
Web front-end for the MindCheck mental health risk screening project.
It reuses src/prediction_engine.py and the saved models in models/ exactly
as the notebooks do (Step 7), so results match the notebook report card.

Pages
-----
1. Risk Assessment      - questionnaire, report, session history
2. Project Information  - overview, methodology, repository structure, author

Run locally:   streamlit run streamlit_app.py
Deploy:        Streamlit Community Cloud -> main file = streamlit_app.py

Privacy note: reports are kept only in the visitor's own session
(st.session_state). Nothing is written to the shared mindcheck.db, so
different visitors can never see each other's results.
"""
import html
import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from prediction_engine import (  # noqa: E402
    SUPPORTED_COUNTRIES_LIST,
    RISK_CATEGORY_NAMES,
    RISK_CATEGORY_COLORS,
    PAKISTAN_HELPLINE_NUMBERS,
    create_full_patient_report,
)

AUTHOR_NAME = "Qasim"
GITHUB_PROFILE = "https://github.com/notjustavibe"
GITHUB_REPO = "https://github.com/notjustavibe/CBT-Based-Mental-Health-Prediction-Sytem_FALL-26_ML"

st.set_page_config(page_title="MindCheck | Mental Health Risk Screening", layout="wide")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, label, p { font-family: 'Inter', sans-serif; }
h1, h2, h3, h4 { font-family: 'Poppins', sans-serif !important; color: #1E3A5F; letter-spacing: -0.01em; }
.block-container { padding-top: 2rem; max-width: 1150px; }
#MainMenu, footer { visibility: hidden; }

/* Hero */
.hero {
  background: linear-gradient(120deg, #1E3A5F 0%, #1F6F8B 60%, #1F8A8A 100%);
  border-radius: 14px; padding: 32px 38px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 10px 26px rgba(30,58,95,0.20);
}
.hero h1 { color:#fff !important; margin:0; font-size:2.1rem; }
.hero p { margin:8px 0 0 0; font-size:1.02rem; opacity:0.92; max-width:680px; }
.chips { margin-top:16px; display:flex; gap:8px; flex-wrap:wrap; }
.chip { background:rgba(255,255,255,0.14); border:1px solid rgba(255,255,255,0.35);
  padding:5px 12px; border-radius:6px; font-size:0.8rem; letter-spacing:0.02em; }

/* Disclaimer */
.note { background:#F1F5F9; border-left:4px solid #1E3A5F; border-radius:8px;
  padding:12px 16px; color:#334155; font-size:0.92rem; margin-bottom:10px; }

/* Cards (bordered containers) */
[data-testid="stVerticalBlockBorderWrapper"] {
  background:#ffffff; border:1px solid #DCE8F0 !important; border-radius:12px !important;
  box-shadow: 0 3px 12px rgba(30,58,95,0.05); }
[data-testid="stForm"] { border:none; padding:0; background:transparent; }

/* Tabs */
button[data-baseweb="tab"] { font-family:'Poppins',sans-serif; font-weight:600; font-size:0.95rem; }
button[data-baseweb="tab"][aria-selected="true"] { color:#1F6F8B; }
div[data-baseweb="tab-highlight"] { background-color:#1F6F8B !important; height:3px; }

/* Buttons */
.stButton > button, [data-testid="stFormSubmitButton"] > button {
  background:#1E3A5F; color:#fff; border:none; border-radius:8px; padding:0.65rem 1.5rem;
  font-family:'Poppins',sans-serif; font-weight:600; letter-spacing:0.01em;
  box-shadow:0 4px 12px rgba(30,58,95,0.28); transition: background .15s ease, transform .15s ease; }
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  background:#1F6F8B; transform: translateY(-1px); color:#fff; border:none; }

/* Inputs */
div[data-baseweb="select"] > div, .stTextInput input { border-radius:8px !important; }

/* Info page */
.section-title { margin:0 0 6px 0; }
.kv { display:flex; justify-content:space-between; padding:7px 0; border-bottom:1px solid #EEF2F6; font-size:0.93rem; }
.kv span:first-child { color:#64748B; }
.kv span:last-child { color:#1E2A3A; font-weight:600; text-align:right; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Models (loaded once per server process)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    models_dir = ROOT / "models"
    logistic = joblib.load(models_dir / "logistic_regression_model.pkl")
    forest = joblib.load(models_dir / "random_forest_model.pkl")
    return logistic, forest


try:
    logistic_package, rf_package = load_models()
except Exception as err:  # most common cause: scikit-learn version mismatch
    st.error(
        "Could not load the trained models. This usually means the scikit-learn "
        "version in requirements.txt differs from the one used to train them."
    )
    st.exception(err)
    st.stop()


# ----------------------------------------------------------------------------
# Report rendering
# ----------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value))


def bar_row(label, pct, color, text):
    pct = max(0.0, min(100.0, float(pct)))
    return (
        "<div style='display:flex;align-items:center;margin:6px 0;'>"
        f"<div style='width:150px;font-size:0.9em;'>{esc(label)}</div>"
        "<div style='flex:1;background:#eee;border-radius:6px;height:14px;'>"
        f"<div style='width:{pct}%;background:{color};height:14px;border-radius:6px;'></div></div>"
        f"<div style='width:70px;text-align:right;font-weight:bold;font-size:0.9em;'>{esc(text)}</div>"
        "</div>"
    )


def clean_tip(text):
    """The engine prefixes the local resource tip with a pin symbol; drop it."""
    return str(text).replace("\U0001F4CD", "").strip()


def report_card_html(r):
    domains = ""
    for d in r["domains"].values():
        domains += (
            f"<div style='background:{d['bg']};border-left:5px solid {d['color']};"
            "padding:12px;border-radius:6px;margin-bottom:10px;color:#222;'>"
            "<div style='display:flex;justify-content:space-between;font-weight:bold;color:#1E3A5F;'>"
            f"<span>{esc(d['label'])}</span>"
            f"<span style='color:{d['color']};'>{esc(d['risk_label'])} ({d['score']} / 10)</span></div>"
            f"<div style='font-size:0.9em;margin-top:4px;'>{esc(d['recommendation'])}</div></div>"
        )

    tips = "".join(
        f"<li style='margin-bottom:6px;'>{esc(clean_tip(t))}</li>" for t in r["recommendations"]
    )

    pakistan = ""
    if r["demo"]["country"] == "Pakistan":
        rows = "".join(
            "<tr>"
            f"<td style='padding:6px;border-bottom:1px solid #ddd;'><b>{esc(s)}</b></td>"
            f"<td style='padding:6px;border-bottom:1px solid #ddd;color:#9E1C1C;font-weight:bold;'>{esc(n)}</td>"
            f"<td style='padding:6px;border-bottom:1px solid #ddd;font-size:0.9em;'>{esc(d)}</td></tr>"
            for s, n, d in PAKISTAN_HELPLINE_NUMBERS
        )
        pakistan = (
            "<div style='background:#F8FAFC;border:1px solid #CBD5E1;padding:12px;"
            "border-radius:8px;margin-top:15px;color:#222;'>"
            "<h4 style='margin:0 0 8px 0;color:#1E3A5F;'>Support Resources: Pakistan</h4>"
            "<table style='width:100%;border-collapse:collapse;text-align:left;'>"
            "<thead><tr style='background:#E2E8F0;'><th style='padding:6px;'>Service</th>"
            "<th style='padding:6px;'>Number</th><th style='padding:6px;'>Details</th></tr></thead>"
            f"<tbody>{rows}</tbody></table></div>"
        )

    votes = "".join(
        bar_row(name, r["proba"][name], RISK_CATEGORY_COLORS[i], f"{r['proba'][name]}%")
        for i, name in enumerate(RISK_CATEGORY_NAMES)
    )

    return (
        f"<div style='font-family:sans-serif;border:2px solid {r['overall_color']};border-radius:12px;"
        "padding:20px;background:#ffffff;color:#222;box-shadow:0 4px 12px rgba(0,0,0,0.08);'>"
        "<div style='border-bottom:2px solid #eee;padding-bottom:12px;'>"
        f"<h2 style='margin:0;color:#1E3A5F;font-size:1.45rem;'>{esc(r['clinic_name'])} — {esc(r['report_title'])}</h2>"
        f"<p style='margin:4px 0 0 0;color:#666;font-size:0.9em;'>Name: <b>{esc(r['patient_name'])}</b> | "
        f"Date: {esc(r['report_date'])} | Country: {esc(r['demo']['country'])}</p></div>"
        f"<div style='background:{r['overall_bg']};padding:16px;border-radius:8px;margin:16px 0;"
        "display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;'>"
        "<div>"
        "<div style='font-size:0.85em;text-transform:uppercase;color:#555;font-weight:bold;'>"
        f"Random Forest verdict ({r['rf_accuracy']}% test accuracy)</div>"
        f"<div style='font-size:1.8em;font-weight:bold;color:{r['overall_color']};'>{esc(r['overall_label'])} Risk</div>"
        f"<div style='font-size:0.9em;color:#444;'>Tree vote confidence: <b>{r['confidence']}%</b> | "
        f"Baseline Logistic Regression: <b>{esc(r['logistic_label'])} Risk</b></div></div>"
        "<div style='text-align:right;'>"
        "<div style='font-size:0.85em;color:#555;'>Overall severity score</div>"
        f"<div style='font-size:2.2em;font-weight:bold;color:#1E3A5F;'>{r['overall_score']} "
        "<span style='font-size:0.5em;color:#777;'>/ 10</span></div></div></div>"
        "<h3 style='color:#1E3A5F;margin-bottom:6px;'>Model Vote Distribution</h3>"
        f"{votes}"
        "<h3 style='color:#1E3A5F;margin:16px 0 10px 0;'>Wellbeing Domain Analysis</h3>"
        f"{domains}"
        "<h3 style='color:#1E3A5F;margin:16px 0 8px 0;'>Recommended Actions</h3>"
        f"<ul style='color:#333;line-height:1.5;'>{tips}</ul>"
        f"{pakistan}</div>"
    )


# ----------------------------------------------------------------------------
# Page 1: Risk Assessment
# ----------------------------------------------------------------------------
JOB_OPTIONS = {"Corporate / Tech": "0", "Business": "1", "Student": "2", "Homemaker": "3", "Others": "4"}
HELP_OPTIONS = {"Likely to ask for help": "1", "Maybe / not sure": "2", "Unlikely to ask": "3"}
MOOD_OPTIONS = {"Low": "1", "Medium": "2", "High": "3"}
INDOOR_OPTIONS = {
    "Go out every day": "1",
    "1-14 days indoors": "2",
    "15-30 days indoors": "3",
    "31-60 days indoors": "4",
    "More than 2 months": "5",
}
COUNTRIES = ["Pakistan"] + [c for c in SUPPORTED_COUNTRIES_LIST if c != "Pakistan"]


def assessment_page():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "latest" not in st.session_state:
        st.session_state.latest = None

    st.markdown(
        """
<div class="hero">
  <h1>MindCheck</h1>
  <p>A machine learning screening tool for stress, anxiety and mood, producing a structured
  Cognitive Behavioral Report.</p>
  <div class="chips">
    <span class="chip">RANDOM FOREST CLASSIFIER</span>
    <span class="chip">FOUR RISK LEVELS</span>
    <span class="chip">FOUR WELLBEING DOMAINS</span>
    <span class="chip">NO DATA STORED ON THE SERVER</span>
  </div>
</div>
<div class="note"><b>Important:</b> MindCheck is an educational screening project and is not a diagnostic
tool. It does not replace a qualified mental health professional. If you are in crisis, contact local
emergency services or a helpline immediately.</div>
""",
        unsafe_allow_html=True,
    )

    tab_assess, tab_history = st.tabs(["Assessment", "Session History"])

    with tab_assess:
        with st.form("assessment_form"):
            left, right = st.columns(2)

            with left.container(border=True):
                st.subheader("Participant Information")
                name = st.text_input("Name (optional)", value="")
                gender = st.selectbox("Gender", ["Male", "Female", "Other"])
                age_group = st.selectbox("Age group", ["Under 25", "25–34", "35–44", "45+"], index=1)
                country = st.selectbox("Country", COUNTRIES)
                occupation = st.selectbox("Occupation", list(JOB_OPTIONS), index=2)
                family = st.selectbox("Family history of mental health conditions", ["No", "Yes"])
                help_seeking = st.selectbox("Likelihood of seeking help", list(HELP_OPTIONS), index=1)
                mood = st.selectbox("Mood swings", list(MOOD_OPTIONS), index=1)
                indoors = st.selectbox("Time spent indoors", list(INDOOR_OPTIONS), index=1)

            with right.container(border=True):
                st.subheader("Self-Assessment")
                st.caption("Rate each item from 1 (low / not at all) to 5 (high / very much).")
                sadness = st.slider("Sadness / low mood", 1, 5, 2)
                worry = st.slider("Worry / anxiety", 1, 5, 3)
                lonely = st.slider("Loneliness", 1, 5, 2)
                friends = st.slider("Friend / family support", 1, 5, 4)
                workload = st.slider("Study / work pressure", 1, 5, 3)
                money = st.slider("Financial stress", 1, 5, 2)
                satisfaction = st.slider("Study / work satisfaction", 1, 5, 4)
                future = st.slider("Concern about the future", 1, 5, 2)
                habits = st.slider("Sleep / habit changes", 1, 5, 2)

            submitted = st.form_submit_button("Generate Report", type="primary")

        if submitted:
            answers = {
                "patient_name": name,
                "gender": gender,
                "age_group": age_group,
                "country": country,
                "occupation": JOB_OPTIONS[occupation],
                "family_history": "1" if family == "Yes" else "0",
                "help_seeking": HELP_OPTIONS[help_seeking],
                "mood_swings_q": MOOD_OPTIONS[mood],
                "days_indoors_q": INDOOR_OPTIONS[indoors],
                "depression": str(sadness),
                "anxiety": str(worry),
                "isolation": str(lonely),
                "social_relationships": str(friends),
                "academic_pressure": str(workload),
                "financial_concerns": str(money),
                "study_satisfaction": str(satisfaction),
                "future_insecurity": str(future),
                "stigma_concern": str(habits),
            }
            report = create_full_patient_report(answers, rf_package, logistic_package)
            st.session_state.latest = report
            st.session_state.history.insert(0, report)

        report = st.session_state.latest
        if report:
            if report["overall_risk"] >= 3:
                st.error(
                    "Your answers indicate a high level of strain. Please consider speaking with a "
                    "trusted person or a mental health professional today. The helplines below are "
                    "free to contact."
                )
            st.markdown(report_card_html(report), unsafe_allow_html=True)
        else:
            st.info("Complete the form above and select Generate Report to view your results.")

    with tab_history:
        st.caption("Stored only in this browser session. Nothing is saved on the server.")
        if not st.session_state.history:
            st.write("No reports have been generated in this session.")
        else:
            rows = [
                {
                    "Date": h["report_date"],
                    "Name": h["patient_name"],
                    "Country": h["demo"]["country"],
                    "Random Forest": h["overall_label"],
                    "Logistic Regression": h["logistic_label"],
                    "Severity (/10)": h["overall_score"],
                    "Confidence (%)": h["confidence"],
                }
                for h in st.session_state.history
            ]
            st.dataframe(rows, width="stretch", hide_index=True)
            if st.button("Clear history"):
                st.session_state.history = []
                st.session_state.latest = None
                st.rerun()


# ----------------------------------------------------------------------------
# Page 2: Project Information
# ----------------------------------------------------------------------------
REPO_TREE = """CBT-Based-Mental-Health-Prediction-Sytem_FALL-26_ML/
├── streamlit_app.py              # Web application (this app)
├── requirements.txt              # Deployment dependencies
├── requirements-notebook.txt     # Full notebook dependencies
├── .streamlit/
│   └── config.toml               # Theme configuration
├── README.md
├── LICENSE
├── mindcheck.db                  # SQLite database (notebook use)
├── Project Proposal (Mindcheck)/
│   └── Project Proposal - MindCheck (...).pdf
├── data/
│   ├── raw/                      # survey.csv, Mental_Health_Dataset.csv.gz
│   ├── interim/                  # global_survey_sample.csv
│   └── processed/                # complete_survey_table.csv, train_test_split.npz,
│                                 # baseline_metrics.json
├── models/
│   ├── logistic_regression_model.pkl
│   ├── random_forest_model.pkl
│   └── model.pkl                 # Copy of the Random Forest package
├── notebooks/
│   ├── Step1_Setup_and_Imports/
│   ├── Step2_Load_Datasets_and_CSV/
│   ├── Step3_Feature_Engineering/
│   ├── Step4_Models_and_Prediction_Engine/
│   │   ├── Baseline_Models/
│   │   ├── Random_Forest/
│   │   └── Prediction_Engine/
│   ├── Step6_Database/
│   ├── Step7_Interactive_CBT_Report/
│   ├── Step8_History_Viewer/
│   └── Step9_Complete_Pipeline_Notebook/
└── src/
    ├── prediction_engine.py      # Feature construction, risk labels, report logic
    └── db.py                     # SQLite helper functions"""


def kv(label, value):
    return f"<div class='kv'><span>{esc(label)}</span><span>{esc(value)}</span></div>"


def info_page():
    st.markdown(
        """
<div class="hero">
  <h1>Project Information</h1>
  <p>Background, methodology and structure of the MindCheck mental health risk screening system.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    main, side = st.columns([2, 1], gap="large")

    with main:
        with st.container(border=True):
            st.subheader("Overview")
            st.write(
                "MindCheck is an interactive machine learning pipeline that screens self-reported "
                "stress, anxiety and mood into four risk levels: Normal, Mild, Moderate and Severe. "
                "It trains and compares three models, then generates a Cognitive Behavioral Report "
                "containing domain scores, practical advice and country-specific support resources, "
                "including helplines for Pakistan."
            )
            st.write(
                "The project was developed for a Machine Learning course (Fall 2026) and is intended "
                "for educational purposes only. It is not a diagnostic instrument."
            )

        with st.container(border=True):
            st.subheader("Methodology")
            st.markdown(
                """
1. **Data.** Two public survey datasets (Mental Health in Tech Survey and the Global Mental Health
   Dataset) are merged into a single 19-feature representation. The larger dataset is sampled to
   30,000 rows with a fixed random seed for reproducibility.
2. **Feature engineering.** 15 base features and 4 interaction features are derived from the
   questionnaire answers.
3. **Modelling.** Linear Regression (rounded), Logistic Regression and Random Forest
   (100 trees, maximum depth 20) are trained on the same stratified 80/20 split.
4. **Evaluation.** Accuracy, confusion matrices and per-class classification reports on a held-out
   test set of 2,411 rows.
5. **Reporting.** The Random Forest prediction is combined with four domain scores (Emotional Health,
   Social Wellbeing, Stress Resilience, Future Outlook) to build the final report.
"""
            )

        with st.container(border=True):
            st.subheader("Model Performance")
            st.dataframe(
                [
                    {"Model": "Linear Regression (rounded)", "Test accuracy": "92.58%"},
                    {"Model": "Logistic Regression", "Test accuracy": f"{logistic_package.get('accuracy')}%"},
                    {"Model": "Random Forest (deployed model)", "Test accuracy": f"{rf_package.get('accuracy')}%"},
                ],
                width="stretch",
                hide_index=True,
            )

        with st.container(border=True):
            st.subheader("Repository Structure")
            st.code(REPO_TREE, language="text")

    with side:
        with st.container(border=True):
            st.subheader("Author")
            st.markdown(
                kv("Name", AUTHOR_NAME)
                + kv("Project", "MindCheck")
                + kv("Course", "Machine Learning, Fall 2026")
                + kv("GitHub", "notjustavibe"),
                unsafe_allow_html=True,
            )
            st.write("")
            st.link_button("GitHub Profile", GITHUB_PROFILE, width="stretch")
            st.link_button("Project Repository", GITHUB_REPO, width="stretch")

        with st.container(border=True):
            st.subheader("Technology")
            st.markdown(
                kv("Language", "Python")
                + kv("Machine learning", "scikit-learn")
                + kv("Data handling", "NumPy, pandas")
                + kv("Interface", "Streamlit")
                + kv("Storage (notebooks)", "SQLite")
                + kv("Notebook widgets", "ipywidgets"),
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.subheader("Privacy")
            st.write(
                "Responses are processed in memory to produce a report. Reports are held only in "
                "your current browser session and are not saved on the server."
            )

        with st.container(border=True):
            st.subheader("Disclaimer")
            st.write(
                "MindCheck is an educational project. If you or someone you know is in crisis, "
                "contact local emergency services or a helpline immediately."
            )


# ----------------------------------------------------------------------------
# Navigation
# ----------------------------------------------------------------------------
pages = [
    st.Page(assessment_page, title="Risk Assessment", url_path="assessment", default=True),
    st.Page(info_page, title="Project Information", url_path="about"),
]
try:
    navigation = st.navigation(pages, position="top")
except TypeError:  # older Streamlit without top navigation
    navigation = st.navigation(pages)
navigation.run()

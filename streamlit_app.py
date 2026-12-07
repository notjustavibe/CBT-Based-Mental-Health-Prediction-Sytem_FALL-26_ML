"""
MindCheck - Streamlit app
=========================
Web front-end for the MindCheck mental health risk screening project.
It reuses src/prediction_engine.py and the saved models in models/ exactly
as the notebooks do (Step 7), so results match the notebook report card.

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

st.set_page_config(page_title="MindCheck", page_icon="🧠", layout="wide")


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
        "<div style='flex:1;background:#eee;border-radius:6px;height:16px;'>"
        f"<div style='width:{pct}%;background:{color};height:16px;border-radius:6px;'></div></div>"
        f"<div style='width:70px;text-align:right;font-weight:bold;font-size:0.9em;'>{esc(text)}</div>"
        "</div>"
    )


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

    tips = "".join(f"<li style='margin-bottom:6px;'>{esc(t)}</li>" for t in r["recommendations"])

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
            "<div style='background:#FFF8E7;border:1px solid #E8A020;padding:12px;"
            "border-radius:8px;margin-top:15px;color:#222;'>"
            "<h4 style='margin:0 0 8px 0;color:#9E1C1C;'>🇵🇰 Pakistan Emergency &amp; Mental Health Helplines</h4>"
            "<table style='width:100%;border-collapse:collapse;text-align:left;'>"
            "<thead><tr style='background:#FCEAE4;'><th style='padding:6px;'>Service</th>"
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
        f"<h2 style='margin:0;color:#1E3A5F;'>{esc(r['clinic_name'])} — {esc(r['report_title'])}</h2>"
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
        "<h3 style='color:#1E3A5F;margin-bottom:6px;'>How the 100 trees voted</h3>"
        f"{votes}"
        "<h3 style='color:#1E3A5F;margin:16px 0 10px 0;'>4-domain wellbeing breakdown</h3>"
        f"{domains}"
        "<h3 style='color:#1E3A5F;margin:16px 0 8px 0;'>Actionable steps</h3>"
        f"<ul style='color:#333;line-height:1.5;'>{tips}</ul>"
        f"{pakistan}</div>"
    )


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "latest" not in st.session_state:
    st.session_state.latest = None

st.title("🧠 MindCheck")
st.caption("A machine learning screen for stress, anxiety and mood, with a Cognitive Behavioral Report.")
st.warning(
    "MindCheck is an educational screening project. It is **not** a diagnostic tool and does not "
    "replace a qualified mental health professional. If you are in crisis, contact local emergency "
    "services or a helpline right away."
)

tab_assess, tab_history, tab_about = st.tabs(["Assessment", "My session history", "About"])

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

with tab_assess:
    with st.form("assessment_form"):
        left, right = st.columns(2)

        with left:
            st.subheader("1. About you")
            name = st.text_input("Your name (optional)", value="")
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            age_group = st.selectbox("Age group", ["Under 25", "25–34", "35–44", "45+"], index=1)
            country = st.selectbox("Country", COUNTRIES)
            occupation = st.selectbox("Occupation", list(JOB_OPTIONS), index=2)
            family = st.selectbox("Family history of mental health issues", ["No", "Yes"])
            help_seeking = st.selectbox("Would you ask for help?", list(HELP_OPTIONS), index=1)
            mood = st.selectbox("Mood swings", list(MOOD_OPTIONS), index=1)
            indoors = st.selectbox("Time spent indoors", list(INDOOR_OPTIONS), index=1)

        with right:
            st.subheader("2. How you feel")
            st.caption("1 = low / not at all, 5 = high / very much")
            sadness = st.slider("Sadness / low mood", 1, 5, 2)
            worry = st.slider("Worry / anxiety", 1, 5, 3)
            lonely = st.slider("Loneliness", 1, 5, 2)
            friends = st.slider("Friend / family support", 1, 5, 4)
            workload = st.slider("Study / work pressure", 1, 5, 3)
            money = st.slider("Money stress", 1, 5, 2)
            satisfaction = st.slider("Study / work happiness", 1, 5, 4)
            future = st.slider("Worry about the future", 1, 5, 2)
            habits = st.slider("Sleep / habit changes", 1, 5, 2)

        submitted = st.form_submit_button("Generate Cognitive Behavioral Report", type="primary")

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
                "Your answers point to a high level of strain. Please consider talking to a trusted "
                "person or a mental health professional today. The helplines below are free to contact."
            )
        st.markdown(report_card_html(report), unsafe_allow_html=True)
    else:
        st.info("Fill in the form and press the button to see your report.")

with tab_history:
    st.caption("Kept only in this browser session. Nothing is stored on the server.")
    if not st.session_state.history:
        st.write("No reports yet this session.")
    else:
        rows = [
            {
                "Date": h["report_date"],
                "Name": h["patient_name"],
                "Country": h["demo"]["country"],
                "Random Forest": h["overall_label"],
                "Logistic Reg.": h["logistic_label"],
                "Severity /10": h["overall_score"],
                "Confidence %": h["confidence"],
            }
            for h in st.session_state.history
        ]
        st.dataframe(rows, width="stretch", hide_index=True)
        if st.button("Clear history"):
            st.session_state.history = []
            st.session_state.latest = None
            st.rerun()

with tab_about:
    st.markdown(
        f"""
**How it works**

1. Your 1-5 answers are converted into 19 features (15 base + 4 interaction features).
2. A Random Forest ({rf_package.get('accuracy')}% test accuracy) predicts one of four risk levels:
   Normal, Mild, Moderate, Severe. A Logistic Regression ({logistic_package.get('accuracy')}%) is shown as a baseline.
3. Four life domains (Emotional Health, Social Wellbeing, Stress Resilience, Future Outlook) are scored
   separately and paired with practical advice and country-specific helplines.

Trained on two public survey datasets (Mental Health in Tech Survey and the Global Mental Health Dataset).
Project: MindCheck, Fall 2026 ML course.
"""
    )

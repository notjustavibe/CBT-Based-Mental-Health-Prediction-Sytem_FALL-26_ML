"""
MindCheck prediction engine (Step 5).

Turns a person's 1-5 slider answers into the 19 clues the models understand,
asks both trained models for a risk level, and builds the full
"Cognitive Behavioral Report" (domain scores, advice, helplines).

This file is written by notebooks/05_prediction_engine.ipynb so the notebook
shows every line of it, and later notebooks can simply import it.
"""
import datetime
import numpy as np

SUPPORTED_COUNTRIES_LIST = [
    'United States', 'United Kingdom', 'Canada', 'Germany',
    'Netherlands', 'Ireland', 'Australia', 'France', 'Pakistan', 'Other'
]

RISK_CATEGORY_NAMES  = ['Normal', 'Mild', 'Moderate', 'Severe']
RISK_CATEGORY_COLORS = ['#2A9E6E', '#E8A020', '#D05020', '#9E1C1C']

CLINIC_TITLE = "Qasim's MindCheck Model"
REPORT_HEADING = "Cognitive Behavioral Report"
RISK_BACKGROUND_COLORS = ['#E8F8F0', '#FEF3E2', '#FCEAE4', '#FAE8E8']

DOMAIN_ADVICE_BOOK = {
    'emotional': {
        0: "Emotional equilibrium is strong. Sustain it through regular reflection, quality sleep, and social engagement.",
        1: "Occasional low moods or anxious thoughts are present. Brief daily mindfulness or journalling can help stabilise.",
        2: "Noticeable emotional strain detected. A conversation with a counsellor or trusted person is strongly advisable.",
        3: "Significant emotional distress indicated. Please reach out to a mental health professional — support is available.",
    },
    'social': {
        0: "Social connections are healthy and supportive. Keep nurturing these bonds — they are a protective factor.",
        1: "Mild social withdrawal present. Scheduling regular low-pressure contact with others can help.",
        2: "Moderate isolation risk detected. Joining a group, class, or community activity can rebuild connection.",
        3: "High isolation risk. Human connection is critical right now — please reach out to someone you trust today.",
    },
    'stress': {
        0: "Stress and workload feel manageable. Maintain current boundaries and healthy coping routines.",
        1: "Moderate stress present. Prioritise tasks, take structured breaks, and protect sleep hours.",
        2: "High stress affecting functioning. Consider speaking to a counsellor about workload and pressure management.",
        3: "Overwhelming stress levels. Seek academic or workplace support and reduce non-essential commitments urgently.",
    },
    'outlook': {
        0: "A positive and grounded outlook on the future. Continue setting small, meaningful goals.",
        1: "Mild uncertainty about the future. Break larger goals into achievable milestones for clarity.",
        2: "Future feels uncertain or threatening. Career or goal-setting guidance can help create a clearer path.",
        3: "Severe future insecurity detected. A mentor, counsellor, or advisor can help you find direction and hope.",
    },
}

OVERALL_ADVICE_LIST = {
    0: [
        "Maintain consistent sleep, exercise, and social routines.",
        "Continue hobbies and activities that bring you meaning.",
        "Perform brief monthly self-check-ins to track any changes.",
    ],
    1: [
        "Introduce 10 minutes of daily mindfulness or breathing exercises.",
        "Target 7–8 hours of sleep each night consistently.",
        "Talk openly with a trusted friend or family member.",
        "Reduce passive screen time, especially before bed.",
    ],
    2: [
        "Schedule a consultation with a counsellor or therapist.",
        "Reduce academic or work commitments where feasible.",
        "Engage in physical activity at least 3 times per week.",
        "Avoid relying on caffeine, alcohol, or substances to cope.",
        "Explore mental health resources available in your institution or workplace.",
    ],
    3: [
        "Seek professional mental health support as a matter of priority.",
        "Inform a trusted person — family, friend, or manager — about how you are feeling.",
        "Contact a mental health helpline if you feel in crisis.",
        "Take medical leave if required; your health must come first.",
        "Actively resist isolation — stay connected with your support network.",
    ],
}

COUNTRY_HELPLINE_BOOK = {
    'United States':  "SAMHSA helpline: 1-800-662-4357. Employee Assistance Programmes (EAPs) are available at most workplaces.",
    'United Kingdom': "NHS Talking Therapies and Mind UK (mind.org.uk) offer free mental health support.",
    'Canada':         "Crisis Services Canada: 1-833-456-4566. Provincial health plans cover counselling.",
    'Germany':        "German statutory health insurance (GKV) covers psychotherapy. Ask your GP for a referral.",
    'Australia':      "Beyond Blue (beyondblue.org.au) and Lifeline (13 11 14) offer free national support.",
    'Netherlands':    "GGZ care is available through Dutch health insurance. Contact your huisarts (GP) for referral.",
    'Ireland':        "Pieta House (116 123) and HSE mental health services are available nationally.",
    'France':         "Numéro National de Prévention du Suicide: 3114. CMPs (mental health centres) are free.",
    'Pakistan':       "Emergency and mental health helpline numbers for Pakistan are listed below.",
    'Other':          "In an emergency, call your local emergency number. findahelpline.com lists free mental health helplines by country.",
}

PAKISTAN_HELPLINE_NUMBERS = [
    ("Police (Madadgar)",          "15",            "Nationwide emergency"),
    ("Rescue 1122",                "1122",          "Ambulance and rescue; availability depends on your province/city"),
    ("Edhi Ambulance",             "115",           "Charity ambulance service, widely available"),
    ("Chhipa Ambulance",           "1020",          "Charity ambulance service"),
    ("Sehat Tahaffuz Helpline",    "1166",          "National health helpline; its Humraaz service connects you to mental health counsellors"),
    ("Rozan Counselling Helpline", "0800-22-444",   "Toll-free (also 0304-111-1741). Mon-Fri, 9:30 am-5:00 pm"),
    ("Taskeen Health Initiative",  "0316-827-5336", "Mon-Sat, 11 am-11 pm. Free support, not a diagnosis"),
]

def convert_1_to_5_into_0_to_1(slider_value):
    """
    Turns a 1-5 slider rating into a clean 0.0 to 1.0 number.
    """
    return (float(slider_value) - 1.0) / 4.0

def convert_1_to_5_into_score_out_of_10(slider_value):
    """
    Turns a 1-5 rating into a 0 to 10 scoreboard number.
    """
    return round(((float(slider_value) - 1.0) / 4.0) * 10.0, 1)

def pick_domain_risk_bucket(raw_1_to_5_score):
    if raw_1_to_5_score <= 2.0: return 0
    elif raw_1_to_5_score <= 3.0: return 1
    elif raw_1_to_5_score <= 4.0: return 2
    return 3

def turn_user_answers_into_19_clues(user_answers, gender_code, age_code):
    """
    Takes the user's simple form answers and calculates the 19 clues for our model.
    """
    depression_level   = int(user_answers['depression'])
    anxiety_level      = int(user_answers['anxiety'])
    isolation_level    = int(user_answers['isolation'])
    social_support     = int(user_answers['social_relationships'])
    work_pressure      = int(user_answers['academic_pressure'])
    money_worry        = int(user_answers['financial_concerns'])
    work_satisfaction  = int(user_answers['study_satisfaction'])
    has_family_history = int(user_answers['family_history'])
    help_seeking_choice= int(user_answers['help_seeking'])
    stigma_worry       = int(user_answers['stigma_concern'])
    mood_swing_choice  = int(user_answers['mood_swings_q'])
    days_indoors_choice= int(user_answers['days_indoors_q'])
    job_category       = int(user_answers['occupation'])

    # Converting 1-5 sliders to 0.0-1.0 decimals
    dep_01  = convert_1_to_5_into_0_to_1(depression_level)
    anx_01  = convert_1_to_5_into_0_to_1(anxiety_level)
    pres_01 = convert_1_to_5_into_0_to_1(work_pressure)
    stg_01  = convert_1_to_5_into_0_to_1(stigma_worry)
    sat_01  = convert_1_to_5_into_0_to_1(work_satisfaction)
    fin_01  = convert_1_to_5_into_0_to_1(money_worry)
    iso_01  = convert_1_to_5_into_0_to_1(isolation_level)
    soc_01  = convert_1_to_5_into_0_to_1(social_support)

    # 15 Basic Clues
    growing_stress   = (dep_01 + anx_01 + pres_01) / 3.0
    changes_habits   = stg_01
    mh_history       = has_family_history * 0.8
    coping_struggles = (dep_01 * 0.5) + ((1.0 - sat_01) * 0.3) + (fin_01 * 0.2)
    work_interest    = ((1.0 - sat_01) * 0.6) + (fin_01 * 0.2) + (pres_01 * 0.2)
    social_weakness  = (iso_01 * 0.6) + ((1.0 - soc_01) * 0.4)
    mh_interview     = (help_seeking_choice - 1.0) / 2.0
    care_options     = float(help_seeking_choice - 1)
    family_risk      = float(has_family_history)
    has_treatment    = 0.0
    mood_swings      = float(mood_swing_choice - 1)
    days_indoors     = float(days_indoors_choice - 1)

    # 4 Combinational Clues
    stress_coping = growing_stress * coping_struggles
    mood_social   = mood_swings    * social_weakness
    indoor_stress = days_indoors   * growing_stress
    care_history  = care_options   * mh_history

    return np.array([[
        growing_stress, changes_habits, mh_history, coping_struggles,
        work_interest, social_weakness, mh_interview, care_options,
        family_risk, has_treatment, mood_swings, days_indoors,
        gender_code, job_category, age_code,
        stress_coping, mood_social, indoor_stress, care_history
    ]], dtype=float)

def create_full_patient_report(user_answers, rf_package, logistic_package):
    """This uses both Logistic Regression and Random Forest to evaluate a user's answers!

    rf_package / logistic_package are the dictionaries saved in the .pkl files

    """
    smart_random_forest_model = rf_package["model"]
    simple_logistic_model     = logistic_package["model"]
    gender_to_num = {'Male': 0, 'Female': 1, 'Other': 2}
    age_to_num    = {'Under 25': 0, '25–34': 1, '35–44': 2, '45+': 3}

    person_name    = (user_answers.get('patient_name') or 'Anonymous').strip()[:80]
    person_gender  = user_answers.get('gender', 'Male')
    person_age     = user_answers.get('age_group', '25–34')
    person_country = user_answers.get('country', 'Pakistan')

    patient_19_clues = turn_user_answers_into_19_clues(
        user_answers,
        gender_to_num.get(person_gender, 0),
        age_to_num.get(person_age, 1)
    )


    winning_risk_number = int(smart_random_forest_model.predict(patient_19_clues)[0])
    forest_probabilities = smart_random_forest_model.predict_proba(patient_19_clues)[0].tolist()


    logistic_risk_number = int(simple_logistic_model.predict(patient_19_clues)[0])


    emotional_avg = (int(user_answers['depression']) + int(user_answers['anxiety'])) / 2.0
    social_avg    = (int(user_answers['isolation']) + (6 - int(user_answers['social_relationships']))) / 2.0
    stress_avg    = (int(user_answers['academic_pressure']) + int(user_answers['financial_concerns']) + (6 - int(user_answers['study_satisfaction']))) / 3.0
    outlook_avg   = float(user_answers['future_insecurity'])

    overall_severity_out_of_10 = round(sum(i * prob for i, prob in enumerate(forest_probabilities)) / 3.0 * 10.0, 1)

    domain_results = {}
    for key, title, avg_val in [
        ('emotional', 'Emotional Health',  emotional_avg),
        ('social',    'Social Wellbeing',  social_avg),
        ('stress',    'Stress Resilience', stress_avg),
        ('outlook',   'Future Outlook',    outlook_avg),
    ]:
        bucket = pick_domain_risk_bucket(avg_val)
        domain_results[key] = {
            'label': title,
            'score': convert_1_to_5_into_score_out_of_10(avg_val),
            'risk': bucket,
            'risk_label': RISK_CATEGORY_NAMES[bucket],
            'color': RISK_CATEGORY_COLORS[bucket],
            'bg': RISK_BACKGROUND_COLORS[bucket],
            'recommendation': DOMAIN_ADVICE_BOOK[key][bucket],
        }

    country_help_text = COUNTRY_HELPLINE_BOOK.get(person_country, COUNTRY_HELPLINE_BOOK['Other'])
    action_tips = list(OVERALL_ADVICE_LIST[winning_risk_number]) + [f" {person_country} resource: {country_help_text}"]

    today_str = f"{datetime.datetime.now().day} {datetime.datetime.now().strftime('%B %Y')}"
    return {
        'patient_name':    person_name,
        'report_date':     today_str,
        'clinic_name':     CLINIC_TITLE,
        'report_title':    REPORT_HEADING,
        'overall_risk':    winning_risk_number,
        'overall_label':   RISK_CATEGORY_NAMES[winning_risk_number],
        'logistic_label':  RISK_CATEGORY_NAMES[logistic_risk_number],
        'overall_color':   RISK_CATEGORY_COLORS[winning_risk_number],
        'overall_bg':      RISK_BACKGROUND_COLORS[winning_risk_number],
        'overall_score':   overall_severity_out_of_10,
        'confidence':      round(max(forest_probabilities) * 100, 1),
        'rf_accuracy':     rf_package.get('accuracy'),
        'logistic_accuracy': logistic_package.get('accuracy'),
        'proba':           {RISK_CATEGORY_NAMES[i]: round(forest_probabilities[i] * 100, 1) for i in range(4)},
        'domains':         domain_results,
        'recommendations': action_tips,
        'demo': {
            'gender':  person_gender,
            'age_group': person_age,
            'country': person_country,
        }
    }

"""
app.py
------
Streamlit web interface for Fake News Detection.

Run with:
    streamlit run app.py
"""

import os
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from predict import predict, load_artifacts, LABEL_MAP
from preprocess import clean_text

# ─────────────────────────────── Page Config ─────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────── Custom CSS ───────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Hero banner */
    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .hero h1 { color: #e94560; font-size: 2.4rem; font-weight: 700; margin: 0; }
    .hero p  { color: #a8b2c1; font-size: 1.05rem; margin-top: 0.5rem; }

    /* Result cards */
    .result-fake {
        background: linear-gradient(135deg, #3a0000, #6b0000);
        border: 1px solid #e94560;
        border-radius: 12px; padding: 1.5rem;
        text-align: center; color: white;
    }
    .result-real {
        background: linear-gradient(135deg, #003a1a, #006b32);
        border: 1px solid #00c853;
        border-radius: 12px; padding: 1.5rem;
        text-align: center; color: white;
    }
    .result-title { font-size: 2rem; font-weight: 700; }
    .confidence   { font-size: 1.2rem; margin-top: 0.5rem; opacity: 0.85; }

    /* Metric boxes */
    .metric-box {
        background: #1e2a3a; border-radius: 10px;
        padding: 1rem; text-align: center;
        border: 1px solid #2e3e50;
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #4fc3f7; }
    .metric-label { font-size: 0.85rem; color: #8899aa; margin-top: 2px; }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #e94560, #c62828);
        color: white; font-weight: 600;
        border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-size: 1rem;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(233,69,96,0.4);
    }

    .stTextArea textarea { border-radius: 10px; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────── Hero ────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>🔍 Fake News Detector</h1>
        <p>Powered by NLP &amp; Machine Learning — Logistic Regression · Naive Bayes · Passive Aggressive Classifier</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────── Sidebar ─────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")
    st.markdown(
        "### How it works\n"
        "1. Select a **Subject** and paste the **News Article**.\n"
        "2. Click **Detect**.\n"
        "3. The system uses **Advanced POS-Aware Lemmatization** to clean the text and an **XGBoost Boosting Model** for classification."
    )
    st.markdown("---")
    st.markdown("### 📂 Dataset")
    st.markdown(
        "Uses the **Fake_news_content_detection.csv** dataset.\n\n"
        "**Binary Mapping:**\n"
        "- 🔴 **Fake**: 'False' or 'Barely-True'\n"
        "- 🟢 **Real**: 'True' or 'Mostly-True'\n\n"
        "Run training to update the model:\n"
        "```\npython train.py\n```"
    )
    st.markdown("---")
    st.markdown("### 🔬 Preprocessing Steps")
    st.markdown("- Lowercase conversion\n- URL & HTML removal\n- Punctuation removal\n- Stopword removal\n- Lemmatization")

# ─────────────────────────────── Main UI ─────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📰 Enter News Article")
    news_tag = st.text_input(
        "Subject / Tag (e.g. politics, health, economy)",
        value="general",
        help="The category of the news helps the model provide better context."
    )
    user_input = st.text_area(
        label="Content",
        height=180,
        placeholder="Paste your news article text here…",
        key="news_input",
    )
    
    btn_col1, btn_col2 = st.columns([1, 4])
    with btn_col1:
        detect_btn = st.button("🔍 Detect", use_container_width=True, type="primary")
    with btn_col2:
        if st.button("🗑️ Clear", use_container_width=False):
            st.session_state["news_input"] = ""
            st.rerun()

with col2:
    st.markdown("### 💡 Example Articles")
    examples = {
        "Real — Climate change": (
            "Scientists from NASA confirmed that global temperatures have risen by 1.2 degrees "
            "Celsius since pre-industrial times. The latest climate report urges nations to cut "
            "carbon emissions by 45% by 2030 to limit warming."
        ),
        "Fake — Miracle cure": (
            "BREAKING: Doctors HATE this one simple trick! Local man cures cancer overnight by "
            "drinking lemon water. Big Pharma trying to SUPPRESS this amazing secret knowledge. "
            "Share before they DELETE this!!!"
        ),
        "Real — Technology": (
            "Google has announced its latest AI model, achieving state-of-the-art performance on "
            "multiple benchmarks. The model was trained on a large corpus of text and code and will "
            "be made available to researchers through an API."
        ),
    }
    for label, example_text in examples.items():
        if st.button(f"📄 {label}", key=label):
            st.session_state["news_input"] = example_text
            st.rerun()

# ─────────────────────────────── Model Loading ───────────────────────
@st.cache_resource(show_spinner="Loading model…")
def get_model():
    try:
        return load_artifacts()
    except FileNotFoundError:
        return None, None

vectorizer, model = get_model()
model_loaded = vectorizer is not None and model is not None

if not model_loaded:
    st.warning(
        "⚠️ **Model not found.** "
        "Please train the model first by running `python train.py` in your terminal. "
        "Make sure `data/Fake_news_content_detection.csv` is present.",
        icon="⚠️",
    )

# ─────────────────────────────── Detection ───────────────────────────
if detect_btn:
    if not user_input.strip():
        st.error("Please enter some news text before clicking Detect.", icon="❌")
    elif not model_loaded:
        st.error("Model is not loaded. Train the model first (`python train.py`).", icon="❌")
    else:
        with st.spinner("Analysing article…"):
            result = predict(user_input, tag=news_tag, vectorizer=vectorizer, model=model)

        st.markdown("---")
        st.markdown("### 📊 Prediction Result")

        # Result card
        if result["raw_label"] == 0:
            card_cls = "result-fake"
        else:
            card_cls = "result-real"

        st.markdown(
            f"""
            <div class="{card_cls}">
                <div class="result-title">{result['label']}</div>
                <div class="confidence">Confidence: <strong>{result['confidence']}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Confidence progress bar
        st.markdown("<br>", unsafe_allow_html=True)
        bar_color = "#e94560" if result["raw_label"] == 0 else "#00c853"
        st.markdown(f"**Confidence Level:** {result['confidence']}%")
        st.progress(int(result["confidence"]) / 100)

        # Preprocessed text expander
        with st.expander("🔬 View Preprocessed Text"):
            cleaned = clean_text(user_input)
            st.code(cleaned if cleaned else "(empty after preprocessing)", language=None)

# ─────────────────────────────── Footer ──────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#556; font-size:0.85rem;'>"
    "Fake News Detector · Built with Python, NLTK, Scikit-learn & Streamlit"
    "</p>",
    unsafe_allow_html=True,
)

"""
predict.py
----------
Prediction module for Fake News Detection.

Loads the saved vectorizer and model then predicts on new text.

Usage (CLI):
    python predict.py "Your news article text here…"
"""

import os
import sys
import joblib
from preprocess import clean_text

MODEL_DIR       = os.path.join(os.path.dirname(__file__), "model")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
MODEL_PATH      = os.path.join(MODEL_DIR, "model.pkl")

LABEL_MAP = {0: "🔴 Fake News", 1: "🟢 Real News"}


def load_artifacts():
    """Load the saved vectorizer and classifier. Returns (vectorizer, model)."""
    if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found!\n"
            "Please run  python train.py  first to train and save the model."
        )
    vectorizer = joblib.load(VECTORIZER_PATH)
    model      = joblib.load(MODEL_PATH)
    return vectorizer, model


def predict(text: str, tag: str = "general", vectorizer=None, model=None) -> dict:
    """
    Predict whether the given news text is Fake or Real.

    Parameters
    ----------
    text       : raw news article string
    tag        : optional category/subject tag (default: 'general')
    vectorizer : pre-loaded TfidfVectorizer (loaded if None)
    model      : pre-loaded classifier (loaded if None)

    Returns
    -------
    dict with keys: label (str), confidence (float 0-100), raw_label (int)
    """
    if vectorizer is None or model is None:
        vectorizer, model = load_artifacts()

    # Match the training logic: tag + text
    full_text = f"{tag} {text}"
    cleaned   = clean_text(full_text)
    features  = vectorizer.transform([cleaned])

    raw_label   = int(model.predict(features)[0])
    
    # Check for probability estimation
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        confidence = round(float(max(proba)) * 100, 2)
    elif hasattr(model, "decision_function"):
        score = model.decision_function(features)[0]
        # Heuristic confidence for non-probabilistic models
        confidence = round(min(abs(float(score)) * 10 + 50, 99.99), 2)
    else:
        confidence = 0.0

    return {
        "raw_label":  raw_label,
        "label":      LABEL_MAP[raw_label],
        "confidence": confidence,
    }


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py \"Your news article text here…\" [tag]")
        sys.exit(1)

    news_text = sys.argv[1]
    tag       = sys.argv[2] if len(sys.argv) > 2 else "general"
    
    print(f"\nInput (Tag: {tag}):\n  {news_text[:100]}...\n")

    try:
        result = predict(news_text, tag=tag)
        print(f"Prediction : {result['label']}")
        print(f"Confidence : {result['confidence']}%\n")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

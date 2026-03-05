"""
train.py
--------
Training script for Fake News Detection.

Usage:
    python train.py

Expects dataset files:
    data/Fake.csv
    data/Real.csv

Saves trained model and vectorizer to:
    model/vectorizer.pkl
    model/model.pkl
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from joblib import Parallel, delayed
from tqdm import tqdm

from preprocess import clean_text
from evaluate import print_metrics, plot_confusion_matrix

# ─────────────────────────────── Paths ───────────────────────────────
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
DATA_FILE = os.path.join(DATA_DIR, "Fake_news_content_detection.csv")

# ─────────────────────────────── Config ──────────────────────────────
TEST_SIZE   = 0.20
RANDOM_SEED = 42
MAX_FEATURES = 10_000
DEFAULT_MODEL = "xgb"   # Updated default to boosting

MODELS = {
    "logistic_regression":     LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced"),
    "naive_bayes":             MultinomialNB(),
    "passive_aggressive":      PassiveAggressiveClassifier(max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced"),
    "random_forest":           RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, class_weight="balanced"),
    "xgb":                     XGBClassifier(n_estimators=200, learning_rate=0.1, random_state=RANDOM_SEED, eval_metric="logloss"),
}

PARAM_GRIDS = {
    "logistic_regression": {
        "C": [0.1, 1, 10],
        "solver": ["liblinear", "lbfgs"]
    },
    "naive_bayes": {
        "alpha": [0.01, 0.1, 1, 10]
    },
    "passive_aggressive": {
        "C": [0.01, 0.1, 1, 10],
        "max_iter": [1000, 2000]
    },
    "random_forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5]
    },
    "xgb": {
        "n_estimators": [100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7]
    }
}


# ─────────────────────────────── Helpers ─────────────────────────────
def load_data() -> pd.DataFrame:
    """Load Fake_news_content_detection.csv and map flags to binary labels."""
    if not os.path.exists(DATA_FILE):
        print(f"\n[ERROR] Dataset file not found: {DATA_FILE}")
        sys.exit(1)

    df = pd.read_csv(DATA_FILE)

    # Define binary labels using vectorized mapping for performance
    label_map = {
        "False": 0, "Barely-True": 0,
        "True": 1, "Mostly-True": 1
    }
    
    df["label"] = -1
    for col, val in label_map.items():
        if col in df.columns:
            df.loc[df[col] == 1, "label"] = val
    
    df = df[df["label"] != -1].copy()
    
    # Rename columns for consistency
    col_rename = {"Text": "text", "Text_Tag": "tag"}
    df = df.rename(columns={k: v for k, v in col_rename.items() if k in df.columns})

    # Shuffle dataset
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"[INFO] Dataset loaded → {len(df):,} articles  "
          f"(Fake: {(df.label==0).sum():,} | Real: {(df.label==1).sum():,})")
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the text content and combine with tags using multiprocessing."""
    print(f"[INFO] Preprocessing {len(df):,} articles using multiprocessing…")
    
    df["full_text"] = df["tag"].fillna("general") + " " + df["text"].fillna("")
    
    # Use joblib Parallel for more stability on Windows
    # n_jobs=-1 uses all cores, but we'll limit it to be safe if memory is low
    n_jobs = min(os.cpu_count() or 2, 4)
    
    print(f"[INFO] Using {n_jobs} parallel workers...")
    try:
        # First try with multiprocessing (default)
        cleaned_list = Parallel(n_jobs=n_jobs)(
            delayed(clean_text)(t) for t in tqdm(df["full_text"], desc="Cleaning")
        )
    except Exception as e:
        print(f"[WARNING] Parallel processing failed: {e}")
        print("[INFO] Falling back to sequential processing...")
        cleaned_list = [clean_text(t) for t in tqdm(df["full_text"], desc="Cleaning")]
    
    df["content_clean"] = cleaned_list
    return df


def train(model_name: str = DEFAULT_MODEL):
    """Full training pipeline."""
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load
    df = load_data()

    # 2. Preprocess
    df = preprocess_data(df)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["content_clean"], df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )
    print(f"[INFO] Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # 4. Vectorize
    print("[INFO] Fitting TF-IDF vectorizer (unigrams + bigrams + sublinear scaling)…")
    # sublinear_tf=True helps with document length variations
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2), sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    # 5. Train with Hyperparameter Tuning
    model = MODELS[model_name]
    param_grid = PARAM_GRIDS.get(model_name, {})
    
    print(f"[INFO] Tuning hyperparameters for: {model_name}...")
    # Using n_jobs=1 for GridSearchCV to avoid nested parallelism issues with joblib in preprocess
    # and to fix Windows serialization/MemoryError crashes when using models like XGBoost.
    # The models themselves (like XGBoost, RandomForest) can still use multi-threading internally.
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=3,
        scoring="f1",
        verbose=1,
        n_jobs=1  # Prevent Loky process spawning which causes MemoryError
    )
    
    grid_search.fit(X_train_vec, y_train)
    
    clf = grid_search.best_estimator_
    print(f"\n[BEST] Parameters: {grid_search.best_params_}")
    print(f"[BEST] F1-Score  : {grid_search.best_score_:.4f}")

    # 6. Evaluate
    y_pred = clf.predict(X_test_vec)
    print_metrics(y_test, y_pred, model_name=model_name)
    plot_confusion_matrix(
        y_test, y_pred,
        model_name=model_name,
        save_path=os.path.join(MODEL_DIR, "confusion_matrix.png"),
    )

    # 7. Save
    vectorizer_path = os.path.join(MODEL_DIR, "vectorizer.pkl")
    model_path      = os.path.join(MODEL_DIR, "model.pkl")
    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(clf,        model_path)
    print(f"\n[INFO] Vectorizer saved → {vectorizer_path}")
    print(f"[INFO] Model saved      → {model_path} ({model_name})")
    print("\n[DONE] Training complete!")


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model_choice = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    if model_choice not in MODELS:
        print(f"[ERROR] Unknown model '{model_choice}'. Choose from: {list(MODELS)}")
        sys.exit(1)
    train(model_name=model_choice)

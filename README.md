## ⚡ Execution Commands

Follow these steps in your terminal inside the `fake_news_detector` folder:

### 1. Set up the Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# For Windows Command Prompt:
venv\Scripts\activate
# For Git Bash / WSL / Linux / MacOS:
source venv/Scripts/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
Make sure `data/Fake_news_content_detection.csv` is present.
```bash
python train.py
```

### 4. Run the Web App
```bash
streamlit run app.py
```

### 5. Prediction via CLI (Optional)
```bash
python predict.py "Your news text here..."
```

### 5. Run predictions from CLI

```bash
python predict.py "Scientists confirm drinking coffee improves brain activity."
```

Output:
```
Prediction : 🟢 Real News
Confidence : 92.4%
```

### 6. Launch the Streamlit web app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 🛠️ Technologies Used

| Category            | Tool / Library                          |
|---------------------|-----------------------------------------|
| Language            | Python 3.9+                             |
| Data Handling       | Pandas, NumPy                           |
| NLP                 | NLTK (tokenization, stopwords, lemmatization) |
| Feature Extraction  | Scikit-learn TF-IDF Vectorizer          |
| ML Algorithms       | Logistic Regression, Naive Bayes, Passive Aggressive Classifier |
| Evaluation          | Scikit-learn metrics, Matplotlib, Seaborn |
| Web Interface       | Streamlit                               |
| Model Persistence   | Joblib                                  |

---

## 🔬 System Workflow

```
User Input (News Text)
        │
        ▼
Text Preprocessing (preprocess.py)
  • Lowercase  • URL/HTML removal
  • Punctuation removal
  • Stopword removal  • Lemmatization
        │
        ▼
TF-IDF Vectorization
  (max 10,000 features, bigrams)
        │
        ▼
Machine Learning Classifier
  Logistic Regression / Naive Bayes /
  Passive Aggressive Classifier
        │
        ▼
Prediction: Fake (0) or Real (1) + Confidence %
```

---

## 📊 Dataset

| Property  | Detail                                      |
|-----------|---------------------------------------------|
| Source    | [Kaggle — Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) |
| Files     | `Fake.csv`, `Real.csv`                      |
| Columns   | title, text, subject, date                  |
| Labels    | Fake = 0, Real = 1                          |

---

## 📈 Expected Performance

| Metric    | Logistic Regression |
|-----------|---------------------|
| Accuracy  | ~98%                |
| Precision | ~98%                |
| Recall    | ~98%                |
| F1-Score  | ~98%                |

Results may vary depending on dataset size and preprocessing choices.

---

## 🔮 Future Enhancements

- [ ] Deep learning models (LSTM, BERT)
- [ ] Real-time news URL verification
- [ ] Browser extension
- [ ] Social media integration
- [ ] Multilingual news detection

---

## 📄 License

This project is for educational purposes only.

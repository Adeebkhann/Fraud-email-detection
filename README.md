# 📧 Fraud Email Detection

A machine learning system that classifies emails as **Fraud/Phishing** or **Genuine** using NLP and text classification. Includes an interactive web app built with Streamlit for real-time predictions.

🔗 **Live Demo:** [https://fraud-email-detection-meuehzlqbsefdqj9prn3yv.streamlit.app/]

---

## 📌 Overview

This project detects fraudulent and phishing emails using a TF-IDF + Logistic Regression pipeline, trained on a combined dataset of **116,000+ real-world emails** from multiple public sources. It achieves **98.47% accuracy** on held-out test data.

---

## ✨ Features

- Cleans and preprocesses raw email text (subject + body)
- Converts text into numerical features using TF-IDF vectorization
- Classifies emails as Fraud or Genuine with a confidence score
- Interactive Streamlit web app for real-time testing
- Deployment-ready — no external runtime downloads required

---

## 🛠️ Tech Stack

- **Python 3**
- **Scikit-learn** — TF-IDF vectorization, Logistic Regression
- **NLTK** — text stemming (PorterStemmer)
- **Pandas** — data handling
- **Streamlit** — web app interface
- **Joblib** — model serialization

---

## 📊 Dataset

Combined from 7 public email datasets to capture diverse fraud patterns:

| Source | Description |
|---|---|
| CEAS_08 | Classic 2008 spam corpus |
| Nazario | Real-world phishing corpus |
| Nigerian_Fraud | Advance-fee scam emails |
| Enron | Genuine business emails |
| Enron-Spam | Additional spam/ham from Enron mailboxes |
| Ling | Genuine + spam mail |
| SpamAssassin | Public spam corpus |

**Total:** 116,202 emails (56,140 genuine / 60,062 fraud)

---

## 🧠 Methodology

1. **Text Cleaning** — lowercase conversion, URL removal, punctuation/number removal, stopword removal, stemming
2. **Feature Extraction** — TF-IDF vectorization (top 10,000 features)
3. **Model Training** — Logistic Regression classifier, 80/20 stratified train-test split
4. **Evaluation** — Accuracy, precision, recall, F1-score, confusion matrix

---

## 📈 Results

| Metric | Score |
|---|---|
| Accuracy | 98.47% |
| Precision (Fraud) | 0.98 |
| Recall (Fraud) | 0.99 |
| Precision (Genuine) | 0.99 |
| Recall (Genuine) | 0.98 |

---

## 📁 Project Structure

```
fraud-email-detector/
├── app.py                       # Streamlit web app
├── requirements.txt             # Python dependencies
├── tfidf_vectorizer_v5.pkl      # Trained TF-IDF vectorizer
├── fraud_email_model_v5.pkl     # Trained Logistic Regression model
├── email_detection1_v2.ipynb    # Notebook: data cleaning
├── email_detection2_v2.ipynb    # Notebook: model training & evaluation
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/Adeebkhann/fraud-email-detector.git
cd fraud-email-detector
pip install -r requirements.txt
```

### Run the app locally

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

### Usage

1. Paste any email's subject and/or body text into the text box
2. Click **"Check Email"**
3. View the prediction (Fraud/Genuine) along with a confidence score

---

## 🔮 Future Improvements

- Add N-gram features to capture phrase-level patterns (e.g. "click here now")
- Incorporate metadata features (URL count, sender domain reputation)
- Experiment with deep learning approaches (LSTM, transformer-based models)
- Expand training data with more modern phishing examples

---

## 🙋 Author

Built as a learning project to explore NLP-based fraud detection.

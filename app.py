"""
Fraud Email Detection - Streamlit App
=======================================
Isse chalane ke liye terminal mein type karo:
    streamlit run app.py
"""

import streamlit as st
import joblib
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------
# 1. Saved vectorizer aur model load karo
# ---------------------------------------------------
@st.cache_resource
def load_model():
    vectorizer = joblib.load('tfidf_vectorizer_v5.pkl')
    model = joblib.load('fraud_email_model_v5.pkl')
    return vectorizer, model

vectorizer, model = load_model()

# ---------------------------------------------------
# 2. Cleaning tools (no external downloads needed)
# ---------------------------------------------------
stemmer = PorterStemmer()
stop_words = set(ENGLISH_STOP_WORDS)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words and len(word) > 2
    ]
    return ' '.join(tokens)

def predict_email(text):
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]
    confidence = probabilities[prediction] * 100
    label = 'FRAUD' if prediction == 1 else 'GENUINE'
    return label, confidence

# ---------------------------------------------------
# 3. Streamlit UI
# ---------------------------------------------------
st.set_page_config(page_title="Fraud Email Detector", page_icon="📧")

st.title("📧 Fraud Email Detection")
st.write("Paste any email's subject/body below and check whether it's Fraud or Genuine.")

email_input = st.text_area(
    "Email Text:",
    height=200,
    placeholder="Example: Congratulations! You have won $1,000,000 lottery. Click here to claim now!"
)

if st.button("Check Email"):
    if email_input.strip() == "":
        st.warning("Please enter some email text first!")
    else:
        label, confidence = predict_email(email_input)

        if label == "FRAUD":
            st.error(f"⚠️ FRAUD DETECTED ({confidence:.1f}% confidence)")
        else:
            st.success(f"✅ GENUINE EMAIL ({confidence:.1f}% confidence)")

        st.progress(int(confidence))

with st.sidebar:
    st.header("ℹ️ About")
    st.write("This model was trained using Logistic Regression + TF-IDF on a combined dataset: CEAS_08, Nazario, Nigerian Fraud, Enron, Ling, SpamAssasin, Enron-Spam.")
    st.write("Accuracy: ~98.47% on test data")
    st.write("Total training emails: 116,202")

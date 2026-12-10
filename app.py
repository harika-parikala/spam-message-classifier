import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download NLTK data (only the first run actually downloads)
for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

@st.cache_resource
def load_model():
    return joblib.load("models/spam_model.pkl")

model = load_model()

st.title("📩 Spam Message Classifier")
st.write("Paste an SMS, email, or support ticket below to check if it is spam.")

message = st.text_area("Your message", height=150)

if st.button("Predict"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(message)
        proba = model.predict_proba([cleaned])[0]
        spam_prob = proba[1]
        ham_prob = proba[0]

        if spam_prob >= 0.5:
            st.error(f"🚨 SPAM  (confidence: {spam_prob * 100:.1f}%)")
        else:
            st.success(f"✅ NOT SPAM  (confidence: {ham_prob * 100:.1f}%)")

        st.write("Probability breakdown")
        st.progress(float(spam_prob), text=f"Spam: {spam_prob * 100:.1f}%")
        st.progress(float(ham_prob), text=f"Not Spam: {ham_prob * 100:.1f}%")
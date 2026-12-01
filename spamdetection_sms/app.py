
import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer


ps = PorterStemmer()

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- NLTK ----------------

@st.cache_resource
def load_nltk():
    nltk.download("punkt_tab", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))

stop_words = load_nltk()
ps = PorterStemmer()

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_models():
    with open("vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    return tfidf, model

try:
    tfidf, model = load_models()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ---------------- TEXT TRANSFORMATION ----------------

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    words = []

    for word in text:
        if word.isalnum():
            if word not in stop_words:
                words.append(ps.stem(word))

    return " ".join(words)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1c, #101a35);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
}

.subtitle {
    text-align: center;
    color: #a5b4fc;
    font-size: 17px;
    margin-bottom: 30px;
}

div.stButton > button {
    width: 100%;
    height: 50px;
    border-radius: 12px;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

div.stButton > button:hover {
    border: 1px solid #a78bfa;
    color: white;
}

textarea {
    border-radius: 12px !important;
}

.footer {
    text-align: center;
    color: #94a3b8;
    margin-top: 50px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🛡️ AI Spam Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Intelligent Email & SMS Spam Classification System</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- MAIN INPUT ----------------

left, right = st.columns([2, 1])

with left:
    st.subheader("📩 Analyze Your Message")

    input_sms = st.text_area(
        "Enter your SMS or Email message:",
        height=180,
        placeholder="Example: Congratulations! You won a free prize..."
    )

    predict_btn = st.button("🚀 Analyze Message")

with right:
    st.subheader("🔐 Security Information")

    st.info("AI-powered message classification")

    st.markdown("""
    **Features**
    - Spam Detection
    - Ham Detection
    - Text Preprocessing
    - Machine Learning
    - TF-IDF Vectorization
    """)

# ---------------- PREDICTION ----------------

if predict_btn:

    if not input_sms.strip():
        st.warning("⚠️ Please enter a message first!")

    else:
        with st.spinner("Analyzing your message..."):

            transformed_sms = transform_text(input_sms)

            vector_input = tfidf.transform([transformed_sms])

            result = model.predict(vector_input)[0]

            probabilities = model.predict_proba(vector_input)[0] \
                if hasattr(model, "predict_proba") else None

        st.divider()

        st.subheader("📊 Prediction Result")

        if result == 1:

            st.error("🚨 SPAM DETECTED!")

            st.markdown("""
            <div style="
                background:linear-gradient(135deg,#450a0a,#7f1d1d);
                padding:25px;
                border-radius:15px;
                border:2px solid #ef4444;
                text-align:center;
            ">
                <div style="font-size:65px;">🚨</div>
                <h1 style="color:#f87171;">Dangerous Message!</h1>
                <p style="color:white;font-size:17px;">
                    This message appears to be Spam.
                </p>
                <h2 style="color:#fca5a5;">⚠️ Stay Alert!</h2>
            </div>
            """, unsafe_allow_html=True)

            st.warning(
                "Avoid clicking suspicious links or sharing personal information."
            )

        else:

            st.success("✅ NOT SPAM!")

            st.markdown("""
            <div style="
                background:linear-gradient(135deg,#052e16,#14532d);
                padding:25px;
                border-radius:15px;
                border:2px solid #22c55e;
                text-align:center;
            ">
                <div style="font-size:65px;">🛡️</div>
                <h1 style="color:#4ade80;">Safe Message!</h1>
                <p style="color:white;font-size:17px;">
                    This message appears to be legitimate.
                </p>
                <h2 style="color:#86efac;">✔ Message Verified!</h2>
            </div>
            """, unsafe_allow_html=True)

        if probabilities is not None:
            st.write("### Prediction Confidence")

            confidence = float(max(probabilities)) * 100

            st.progress(confidence / 100)

            st.metric(
                label="Model Confidence",
                value=f"{confidence:.2f}%"
            )

        with st.expander("View Processed Message"):
            st.write(transformed_sms)

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    🛡️ AI Spam Detector | Machine Learning Project
    <br>
    Built with Python, Streamlit, NLTK and Scikit-learn
</div>
""", unsafe_allow_html=True)

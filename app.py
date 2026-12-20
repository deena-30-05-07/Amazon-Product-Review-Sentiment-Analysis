
import streamlit as st
import joblib
import re
import pandas as pd
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Amazon Sentiment Analysis",
    page_icon="🛒",
    layout="wide"
)

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("improved_sentiment_model.joblib")

model = load_model()

# Header
st.title("🛒 Amazon Product Review Sentiment Analysis")
st.write("Analyze customer reviews using Machine Learning and NLP.")

st.divider()

# Dashboard metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model Accuracy", "87.28%")

with col2:
    st.metric("Training Reviews", "20,000")

with col3:
    st.metric("Testing Reviews", "5,000")

st.divider()

# Review input
st.subheader("🔍 Analyze Customer Review")

review = st.text_area(
    "Enter your product review:",
    placeholder="Example: Amazing product with excellent quality..."
)

if st.button("Analyze Review", type="primary"):
    if review.strip():

        cleaned = clean_text(review)

        if not cleaned:
            st.warning("Please enter a valid review.")
        else:
            prediction = model.predict([cleaned])[0]
            probabilities = model.predict_proba([cleaned])[0]

            classes = model.named_steps["classifier"].classes_
            probability_data = dict(zip(classes, probabilities))

            confidence = probability_data[prediction] * 100

            st.subheader("Prediction Result")

            if prediction == "positive":
                st.success("😊 POSITIVE REVIEW")
            else:
                st.error("😞 NEGATIVE REVIEW")

            st.metric("Prediction Confidence", f"{confidence:.2f}%")

            # Probability chart
            chart_df = pd.DataFrame({
                "Sentiment": ["Negative", "Positive"],
                "Probability": [
                    probability_data["negative"] * 100,
                    probability_data["positive"] * 100
                ]
            })

            st.subheader("Sentiment Probability")

            st.bar_chart(
                chart_df.set_index("Sentiment")
            )

    else:
        st.warning("Please enter a review first.")

st.divider()

# Sample reviews
st.subheader("📝 Sample Reviews")

samples = [
    "Amazing product with excellent quality.",
    "Worst purchase. Completely waste of money.",
    "Good performance and fast delivery.",
    "The product is damaged and does not work."
]

for sample in samples:
    st.write("•", sample)

st.divider()

st.caption("Amazon Product Review Sentiment Analysis | Machine Learning Project")

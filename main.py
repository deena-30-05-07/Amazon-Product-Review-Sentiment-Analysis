
import pandas as pd
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train_model():
    train_df = pd.read_csv("amazon_train_reviews.csv")
    test_df = pd.read_csv("amazon_test_reviews.csv")

    train_df["review"] = train_df["review"].apply(clean_text)
    test_df["review"] = test_df["review"].apply(clean_text)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    model.fit(train_df["review"], train_df["sentiment"])

    predictions = model.predict(test_df["review"])

    print("Accuracy:", accuracy_score(
        test_df["sentiment"], predictions
    ) * 100, "%")

    print("\nClassification Report:")
    print(classification_report(
        test_df["sentiment"], predictions
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        test_df["sentiment"], predictions,
        labels=["negative", "positive"]
    ))

    joblib.dump(model, "improved_sentiment_model.joblib")
    print("\nModel saved successfully!")

    return model


def predict_review(model, review):
    cleaned = clean_text(review)
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence = max(probabilities) * 100

    print("\nReview:", review)
    print("Sentiment:", prediction.upper())
    print("Confidence:", round(confidence, 2), "%")


if __name__ == "__main__":
    model = train_model()

print("\n--- Custom Review Predictions ---")

predict_review(model, "Amazing product with excellent quality.")
predict_review(model, "Worst purchase. Completely waste of money.")
predict_review(model, "Good performance and fast delivery.")
predict_review(model, "The product is damaged and does not work.")
predict_review(model, "I am extremely disappointed with this product.")
predict_review(model, "Excellent value for money. I love it.")
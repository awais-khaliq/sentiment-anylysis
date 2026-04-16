import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────
#  Text Cleaning
# ──────────────────────────────────────────────

def clean_text(text):
    """
    Clean and normalize a raw review string.
    Lowercases, strips punctuation, removes numbers and extra spaces.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove links
    text = re.sub(r"<.*?>", "", text)                    # remove html tags
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\d+", "", text)                      # remove numbers
    text = re.sub(r"\s+", " ", text).strip()             # collapse spaces
    return text


# ──────────────────────────────────────────────
#  Sample Dataset (built-in so it runs without downloads)
# ──────────────────────────────────────────────

SAMPLE_REVIEWS = [
    ("This product is absolutely amazing, I love it!", "positive"),
    ("Great quality, fast shipping. Would buy again.", "positive"),
    ("Works perfectly. Exactly what I was looking for.", "positive"),
    ("Decent product for the price. Pretty happy with it.", "positive"),
    ("Good value, no complaints so far.", "positive"),
    ("Exceeded my expectations. Highly recommend!", "positive"),
    ("Really solid build quality. Impressed.", "positive"),
    ("Five stars! Best purchase I've made this year.", "positive"),
    ("Love the design. Feels premium.", "positive"),
    ("Arrived early and works flawlessly.", "positive"),
    ("Terrible. Broke after two days of use.", "negative"),
    ("Complete waste of money. Do not buy.", "negative"),
    ("Arrived damaged and customer service was no help.", "negative"),
    ("Nothing like the photos. Very disappointed.", "negative"),
    ("Stopped working after a week. Total junk.", "negative"),
    ("Worst product I have ever bought. Avoid!", "negative"),
    ("Poor quality materials. Feels cheap and flimsy.", "negative"),
    ("Didn't match the description at all.", "negative"),
    ("Returned immediately. Not worth the price.", "negative"),
    ("Packaging was destroyed and product was broken.", "negative"),
    ("It's okay. Not great but not terrible either.", "neutral"),
    ("Average product. Does the job I guess.", "neutral"),
    ("Nothing special but it works as advertised.", "neutral"),
    ("Mediocre quality. Expected more for the price.", "neutral"),
    ("It's fine. Neither impressed nor disappointed.", "neutral"),
    ("Shipped on time. Product is just average.", "neutral"),
    ("Not bad. Could be better though.", "neutral"),
    ("Does what it says. Nothing more, nothing less.", "neutral"),
    ("Pretty standard. Wouldn't buy again but not awful.", "neutral"),
    ("Alright product. Some things I liked, some I didn't.", "neutral"),
]


def load_sample_data():
    df = pd.DataFrame(SAMPLE_REVIEWS, columns=["review", "sentiment"])
    df["review"] = df["review"].apply(clean_text)
    return df


# ──────────────────────────────────────────────
#  Model Training
# ──────────────────────────────────────────────

def train_model(df):
    X = df["review"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print("=" * 50)
    print("  MODEL TRAINING COMPLETE")
    print("=" * 50)
    print(f"  Accuracy : {accuracy * 100:.1f}%")
    print()
    print(classification_report(y_test, y_pred))

    return model, vectorizer


# ──────────────────────────────────────────────
#  Prediction
# ──────────────────────────────────────────────

def predict(text, model, vectorizer):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]
    probabilities = model.predict_proba(vec)[0]
    confidence = max(probabilities) * 100

    label_map = {
        "positive": "😊 Positive",
        "negative": "😞 Negative",
        "neutral":  "😐 Neutral",
    }

    return {
        "input": text,
        "sentiment": label_map.get(prediction, prediction),
        "confidence": f"{confidence:.1f}%",
    }


# ──────────────────────────────────────────────
#  Save / Load Model
# ──────────────────────────────────────────────

def save_model(model, vectorizer, model_path="model.pkl", vec_path="vectorizer.pkl"):
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    print(f"Model saved to {model_path}")
    print(f"Vectorizer saved to {vec_path}")


def load_model(model_path="model.pkl", vec_path="vectorizer.pkl"):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer


# ──────────────────────────────────────────────
#  Main Demo
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\nLoading data...")
    df = load_sample_data()
    print(f"Dataset loaded: {len(df)} reviews\n")

    model, vectorizer = train_model(df)

    test_reviews = [
        "This is hands down the best thing I have bought all year.",
        "Absolute garbage. Fell apart the first time I used it.",
        "It works fine I guess. Nothing impressive.",
        "Great packaging and the product looks exactly like the photos!",
        "Disappointed. Took forever to arrive and quality is poor.",
    ]

    print("\n" + "=" * 50)
    print("  LIVE PREDICTIONS")
    print("=" * 50)
    for review in test_reviews:
        result = predict(review, model, vectorizer)
        print(f"\nReview    : {result['input']}")
        print(f"Sentiment : {result['sentiment']}")
        print(f"Confidence: {result['confidence']}")

    save_model(model, vectorizer)

# Sentiment Analysis on Product Reviews

A machine learning project that reads customer reviews and classifies them as **positive**, **negative**, or **neutral** — built with Python and scikit-learn.

This was one of those projects where I learned more from the messy, real-world data than from the model itself. Getting the text cleaning right and handling sarcastic or mixed reviews was the trickiest part.

---

## What it does

- Cleans and preprocesses raw review text (removes links, punctuation, noise)
- Converts text into numerical features using TF-IDF vectorization
- Trains a Logistic Regression classifier on labeled review data
- Predicts sentiment with a confidence score
- Saves and reloads the trained model so you don't retrain every time

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| scikit-learn | ML model + TF-IDF |
| pandas / numpy | Data handling |
| joblib | Model saving/loading |

---

## How to run it

**1. Clone the repo**
```bash
git clone https://github.com/awaiskhaliq/sentiment-analysis.git
cd sentiment-analysis
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the analyzer**
```bash
python sentiment_analyzer.py
```

You'll see the model train, evaluate itself, and then run predictions on 5 sample reviews.

---

## Sample Output

```
MODEL TRAINING COMPLETE
Accuracy : 83.3%

LIVE PREDICTIONS

Review    : This is hands down the best thing I have bought all year.
Sentiment : 😊 Positive
Confidence: 94.2%

Review    : Absolute garbage. Fell apart the first time I used it.
Sentiment : 😞 Negative
Confidence: 91.7%

Review    : It works fine I guess. Nothing impressive.
Sentiment : 😐 Neutral
Confidence: 78.3%
```

---

## Project Structure

```
sentiment-analysis/
│
├── sentiment_analyzer.py   # Main script (cleaning, training, prediction)
├── requirements.txt        # Dependencies
└── README.md               # You're reading it
```

---

## What I'd improve with more time

- Train on a much larger real-world dataset (Amazon reviews, Yelp, etc.)
- Add a simple web interface so anyone can type a review and get a result
- Experiment with transformer-based models like BERT for better accuracy
- Handle sarcasm and mixed-sentiment reviews better

---

## Author

**Awais Bin Abdul Khaliq**  
BS Computer Science — FAST NUCES, Peshawar  
awaiskhaliq0007@gmail.com

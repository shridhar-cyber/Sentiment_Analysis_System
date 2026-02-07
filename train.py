import pandas as pd
import nltk
import re
import pickle

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Download resources (safe if already downloaded)
nltk.download("stopwords")
nltk.download("wordnet")

# -------------------------------
# Load dataset
# -------------------------------
data = pd.read_csv("data/dataset.csv")

# Normalize column names
data.columns = data.columns.str.strip().str.lower()

# Expecting: text, label
print("Columns found:", data.columns)

# Rename for consistency
data = data.rename(columns={"text": "text", "label": "sentiment"})

# Drop missing values
data = data.dropna(subset=["text", "sentiment"])

# Convert sentiment to string
data["sentiment"] = data["sentiment"].astype(str)

print("Unique labels:", data["sentiment"].unique())

# -------------------------------
# Text preprocessing
# -------------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

data["clean_text"] = data["text"].apply(clean_text)

# -------------------------------
# Train / Test Split
# -------------------------------
X = data["clean_text"]
y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# Model
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# -------------------------------
# Evaluation
# -------------------------------
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

# -------------------------------
# Save model
# -------------------------------
with open("model/sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model training complete & saved")

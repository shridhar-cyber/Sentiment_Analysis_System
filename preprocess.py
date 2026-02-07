import re
import nltk
from nltk.corpus import stopwords

# Make sure stopwords are available
# nltk.download('stopwords')

stop_words = set(stopwords.words("english"))

# Keep negation words (important for sentiment)
NEGATIONS = {"not", "no", "never"}

def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)

    cleaned_words = []
    for word in text.split():
        if word not in stop_words or word in NEGATIONS:
            cleaned_words.append(word)

    return " ".join(cleaned_words)

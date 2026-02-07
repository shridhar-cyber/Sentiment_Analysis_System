import streamlit as st
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import re


nltk.download("vader_lexicon")


sid = SentimentIntensityAnalyzer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)      # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)     # remove special characters
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_sentiment(text):
    scores = sid.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        return "Positive ", scores
    elif compound <= -0.05:
        return "Negative ", scores
    else:
        return "Neutral ", scores


st.set_page_config(page_title="Sentiment Analysis System")

st.title(" Sentiment Analysis System")
st.write("Enter a sentence and check its sentiment")

user_input = st.text_area("Enter your text here")

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        clean = clean_text(user_input)
        sentiment, scores = predict_sentiment(clean)

        st.subheader("Result")
        st.success(f"**Sentiment:** {sentiment}")

        st.subheader("Sentiment Scores")
        st.json(scores)

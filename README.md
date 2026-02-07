
# AI-Based Sentiment Analysis for Social Media

# Project Overview:

This project is an AI-powered sentiment analysis system that classifies social media text into Positive, Negative, or Neutral categories.
It uses Natural Language Processing (NLP) and Machine Learning techniques to understand human emotions expressed in text.

The system also includes an interactive Streamlit web interface where users can enter text and instantly see sentiment predictions along with confidence scores.

# Objectives:

>To preprocess raw social media text using NLP techniques

>To train a machine learning model for sentiment classification

>To build a simple and user-friendly web application

>To accurately detect neutral sentiment, not just positive or negative

# Technologies Used

>Python 

>Pandas & NumPy – Data handling

>NLTK – Text preprocessing

>Scikit-learn – TF-IDF & Logistic Regression

>Streamlit – Web application interface

>Pickle – Model serialization

# Project Structure
sentiment_analysis_system/
│
|- data/
│   |- sentiment_data.csv
│
|- model/
│   |- sentiment_model.pkl
│   |- vectorizer.pkl
│
|
|- preprocess.py
|- train.py
|- app.py
|- requirements.txt
|- README.md

# Dataset Description

The dataset contains social media text samples and corresponding sentiment labels.





# Model Description

>Vectorization: TF-IDF with unigrams and bigrams

>Classifier: Logistic Regression (Multinomial)

>Training Type: Multi-class classification

>Neutral Detection: Probability-based confidence threshold

>This approach improves real-world sentiment prediction accuracy.

# How to Run the Project
> Create Virtual Environment (Optional but Recommended)
python -m venv venv
venv\Scripts\activate

> Install Dependencies
pip install -r requirements.txt

> Train the Model
python train.py

> Run the Web Application
streamlit run app.py

# Sample Test Inputs

*  Positive

I absolutely love this product, it works perfectly!


*  Negative

This service was terrible and very disappointing.


*  Neutral

The product was delivered yesterday.

# Output

>Sentiment category (Positive / Negative / Neutral)

>Prediction confidence for each class

>Simple visual feedback using Streamlit alerts

# Key Learnings

>Practical use of NLP preprocessing techniques

>Understanding multi-class sentiment classification

>Handling class imbalance and neutral sentiment

>Building and deploying ML models with Streamlit

 


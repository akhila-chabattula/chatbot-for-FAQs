import streamlit as st
import pandas as pd
import nltk
import re

from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')

# ------------------------------
# FAQ Dataset
# ------------------------------

faq_data = {
    "Question": [
        "What is NLP?",
        "What is Machine Learning?",
        "What is Artificial Intelligence?",
        "What is Python?",
        "What is Deep Learning?",
        "What are embeddings?",
        "What is cosine similarity?",
        "What is Streamlit?"
    ],

    "Answer": [
        "NLP stands for Natural Language Processing.",
        "Machine Learning enables computers to learn from data.",
        "Artificial Intelligence is the simulation of human intelligence by machines.",
        "Python is a popular programming language used in AI and Data Science.",
        "Deep Learning is a subset of Machine Learning based on neural networks.",
        "Embeddings are numerical representations of text used by AI models.",
        "Cosine Similarity measures similarity between two vectors.",
        "Streamlit is a Python framework for creating web applications."
    ]
}

faq_df = pd.DataFrame(faq_data)

# ------------------------------
# NLP Preprocessing
# ------------------------------

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)

    tokens = word_tokenize(text)

    return " ".join(tokens)

faq_df["Processed"] = faq_df["Question"].apply(preprocess)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    faq_df["Processed"]
)

# ------------------------------
# Streamlit UI
# ------------------------------

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#1f1f2e,#2c3e50);
color:white;
}

.main-title{
text-align:center;
font-size:50px;
font-weight:bold;
color:white;
}

.subtitle{
text-align:center;
font-size:18px;
color:#dddddd;
margin-bottom:20px;
}

.answer-box{
background:linear-gradient(to right,#00c853,#64ffda);
padding:15px;
border-radius:10px;
font-size:20px;
font-weight:bold;
color:white;
margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

st.markdown(
'<div class="main-title">🤖 FAQ Chatbot</div>',
unsafe_allow_html=True)

st.markdown(
'<div class="subtitle">Ask a question related to FAQs</div>',
unsafe_allow_html=True)

user_question = st.text_input(
"Enter your question:"
)

if st.button("Send"):

    if user_question.strip():

        processed_question = preprocess(
            user_question
        )

        user_vector = vectorizer.transform(
            [processed_question]
        )

        similarity_scores = cosine_similarity(
            user_vector,
            faq_vectors
        )

        best_match_index = similarity_scores.argmax()

        best_score = similarity_scores[0][best_match_index]

        if best_score > 0.2:

            answer = faq_df.iloc[
                best_match_index
            ]["Answer"]

        else:
            answer = "Sorry, I couldn't find a matching answer."

        st.markdown(
        '<div class="answer-box">Answer</div>',
        unsafe_allow_html=True)

        st.write(answer)

    else:
        st.warning("Please enter a question.")
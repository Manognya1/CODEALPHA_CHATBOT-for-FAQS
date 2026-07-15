import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page Settings
st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 College FAQ Chatbot")
st.write("Ask any college-related question.")

# Load CSV
faq = pd.read_csv("faq.csv")

questions = faq["Question"]
answers = faq["Answer"]

# Convert questions into vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# User Input
user_question = st.text_input("Type your question")

if st.button("Get Answer"):

    if user_question.strip() == "":
        st.warning("Please enter a question.")

    else:

        user_vector = vectorizer.transform([user_question])

        similarity = cosine_similarity(
            user_vector,
            question_vectors
        )

        best_match = similarity.argmax()
        score = similarity[0][best_match]

        if score > 0.3:

            st.success("Answer")

            st.write(answers[best_match])

        else:

            st.error("Sorry! I couldn't find an answer.")

import streamlit as st
import nltk
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK stopwords
@st.cache_resource
def download_nltk_data():
    nltk.download("stopwords", quiet=True)
    return set(nltk.corpus.stopwords.words("english"))

stop_words = download_nltk_data()
stemmer = PorterStemmer()

# FAQ Dataset
faqs = [
    {
        "question": "What is Python?",
        "answer": "Python is a high-level, interpreted programming language known for its simple syntax."
    },
    {
        "question": "Who developed Python?",
        "answer": "Python was created by Guido van Rossum and first released in 1991."
    },
    {
        "question": "What are Python variables?",
        "answer": "Variables are names used to store data values in Python."
    },
    {
        "question": "What are Python data types?",
        "answer": "Common Python data types include int, float, string, boolean, list, tuple, set, and dictionary."
    },
    {
        "question": "What is a list in Python?",
        "answer": "A list is an ordered and changeable collection that can store multiple items."
    },
    {
        "question": "What is a tuple in Python?",
        "answer": "A tuple is an ordered collection that cannot be changed after creation."
    },
    {
        "question": "What is a dictionary in Python?",
        "answer": "A dictionary stores data in key-value pairs."
    },
    {
        "question": "What is a function in Python?",
        "answer": "A function is a reusable block of code that performs a specific task."
    },
    {
        "question": "What is a loop in Python?",
        "answer": "A loop is used to execute a block of code repeatedly. Python supports for and while loops."
    },
    {
        "question": "What is an if statement?",
        "answer": "An if statement is used to execute code based on a condition."
    },
    {
        "question": "What is object-oriented programming?",
        "answer": "Object-oriented programming is a programming approach based on classes and objects."
    },
    {
        "question": "What is a class in Python?",
        "answer": "A class is a blueprint for creating objects."
    },
    {
        "question": "What is an object in Python?",
        "answer": "An object is an instance of a class."
    },
    {
        "question": "What is exception handling?",
        "answer": "Exception handling manages runtime errors using try, except, else, and finally blocks."
    },
    {
        "question": "What is a module in Python?",
        "answer": "A module is a Python file containing reusable code such as functions and variables."
    },
    {
        "question": "What is a library in Python?",
        "answer": "A library is a collection of reusable code that helps developers perform different tasks."
    },
    {
        "question": "What is indentation in Python?",
        "answer": "Indentation refers to spaces at the beginning of a line. Python uses indentation to define code blocks."
    },
    {
        "question": "What is a comment in Python?",
        "answer": "A comment is text ignored by Python, commonly written using the # symbol."
    },
    {
        "question": "What is the difference between a list and a tuple?",
        "answer": "Lists are mutable, which means they can be changed. Tuples are immutable and cannot be changed after creation."
    },
    {
        "question": "What is a lambda function?",
        "answer": "A lambda function is a small anonymous function defined using the lambda keyword."
    }
]

# NLP Text Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    words = [
        stemmer.stem(word)
        for word in words
    ]

    return " ".join(words)


# Prepare FAQ questions
questions = [faq["question"] for faq in faqs]

processed_questions = [
    preprocess_text(question)
    for question in questions
]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True
)

faq_vectors = vectorizer.fit_transform(processed_questions)


# Find the best matching FAQ
def get_answer(user_question):

    processed_query = preprocess_text(user_question)

    if not processed_query.strip():
        return "Please enter a meaningful question."

    query_vector = vectorizer.transform([processed_query])

    similarities = cosine_similarity(
        query_vector,
        faq_vectors
    )

    best_match_index = similarities.argmax()
    best_score = similarities[0][best_match_index]

    if best_score < 0.20:
        return (
            "Sorry, I could not find a suitable answer. "
            "Please try asking a Python-related question."
        )

    return faqs[best_match_index]["answer"]


# Streamlit User Interface
st.set_page_config(
    page_title="Python FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Python FAQ Chatbot")

st.write(
    "Welcome! Ask me anything about Python programming."
)

st.caption(
    "Powered by NLP, TF-IDF and Cosine Similarity"
)

st.divider()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

# User input
user_question = st.chat_input(
    "Type your Python question here..."
)

if user_question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    with st.chat_message("user"):
        st.write(user_question)

    answer = get_answer(user_question)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    with st.chat_message("assistant"):
        st.write(answer)

# Clear chat button
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

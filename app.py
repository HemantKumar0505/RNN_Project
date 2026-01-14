import streamlit as st
import tensorflow as tf
import numpy as np

# ------------------------------
# 1. Load Saved Model
# ------------------------------
model = tf.keras.models.load_model("simple_rnn_imdb.h5")

max_features = 1000
max_len = 300

# ------------------------------
# 2. Load IMDB Word Index
# ------------------------------
word_index = tf.keras.datasets.imdb.get_word_index()

# Reverse mapping for debug purposes (optional)
reverse_index = {v+3: k for k, v in word_index.items()}
reverse_index[0] = "<PAD>"
reverse_index[1] = "<START>"
reverse_index[2] = "<UNK>"
reverse_index[3] = "<UNUSED>"

# ------------------------------
# 3. Encoding Function
# ------------------------------
def encode_review(text):
    tokens = text.lower().split()
    
    encoded = [1]  # <- START token

    for word in tokens:
        if word in word_index and word_index[word] < max_features:
            encoded.append(word_index[word])
        else:
            encoded.append(2)   # UNKNOWN token

    return encoded

# ------------------------------
# 4. Predict Function
# ------------------------------
def predict_sentiment(text):
    encoded = encode_review(text)
    padded = tf.keras.preprocessing.sequence.pad_sequences([encoded], maxlen=max_len)
    prediction = model.predict(padded)[0][0]
    sentiment = "Positive 😀" if prediction > 0.5 else "Negative 😞"
    return sentiment, prediction


# ------------------------------
# 5. Streamlit UI
# ------------------------------
st.title("🎬 IMDB Movie Review Sentiment Analysis")
st.write("Simple RNN model predicts whether a review is **Positive** or **Negative**.")

review_input = st.text_area("Enter a movie review:", height=200)

if st.button("Predict Sentiment"):
    if review_input.strip() == "":
        st.warning("Please enter a review text!")
    else:
        sentiment, score = predict_sentiment(review_input)
        st.subheader(f"Prediction: **{sentiment}**")
        st.write(f"Confidence Score: `{score:.4f}`")

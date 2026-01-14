# 🎬 IMDB Sentiment Analysis using Simple RNN

This project performs binary sentiment analysis (Positive vs Negative) on IMDB movie reviews using a Simple Recurrent Neural Network (RNN) built with TensorFlow & Keras.

---

## 📌 Problem Statement

Given a text-based movie review, classify the sentiment as:

- **Positive (1)**
- **Negative (0)**

This is a fundamental **NLP (Natural Language Processing)** problem called **sentiment classification**.

---

## 📂 Dataset Information

- Dataset: **IMDB Movie Review Dataset**
- Samples: **50,000**
- Labels: Binary (0 = Negative, 1 = Positive)
- Loaded using:

```python
tf.keras.datasets.imdb.load_data(num_words=1000)

🧹 Preprocessing Steps

✔ Integer tokenized reviews (already provided by Keras)
✔ Custom 80–20 split
✔ Sequence Padding (so all reviews have equal length):

max_len = 300
pad_sequences()


This ensures consistent shape for RNN training.

🧠 Model Architecture

The model uses a Simple RNN-based NN:

Embedding(1000 → 128)
SimpleRNN(128, activation='tanh')
Dense(1, activation='sigmoid')

Layer Explanation
Layer	Role
Embedding	Converts integers to dense word vectors
SimpleRNN	Learns sequential patterns
Dense	Outputs probability (sigmoid)
⚙️ Training Configuration
Component	Setting
Optimizer	Adam
Loss	Binary Crossentropy
Metrics	Accuracy
Epochs	14
Batch Size	32
Validation Split	0.2
EarlyStopping	Enabled (patience=5)

EarlyStopping avoids overfitting and restores best model weights.

📊 Model Results & Visualization

Training and validation graphs include:

✔ Accuracy curves
✔ Loss curves

Generated using Matplotlib.

Typical accuracy levels:

Training Accuracy: 80–85%

Test Accuracy: 78–82%

(Varies based on randomness and hyperparameters)

🧪 Model Evaluation

Model evaluated using:

model.evaluate(X_test, y_test)


Outputs include:

Test Loss

Test Accuracy

🔍 Prediction Example

Predicting sentiment for a sample review:

prediction = model.predict(sample_review.reshape(1,-1))


Output Interpretation:

✔ score > 0.5 → Positive
✔ score ≤ 0.5 → Negative

Predicted vs Actual comparison printed in console.

💾 Model Saving

Trained model stored as:

simple_rnn_imdb.h5


This allows reloading for later inference or deployment.

🧰 Tech Stack Used
Category	Technology
Language	Python
Framework	TensorFlow / Keras
Dataset	IMDB
Libraries	NumPy, Matplotlib
Model Type	Simple RNN
Task	Sentiment Analysis
Callback	EarlyStopping
🚀 Possible Future Improvements

To enhance performance, we can apply:

✔ Replace SimpleRNN with LSTM or GRU
✔ Add Bidirectional layers
✔ Add Dropout regularization
✔ Use GloVe / Word2Vec embeddings
✔ Deploy using Streamlit / Flask / FastAPI
✔ Add text decoding to show real words
✔ Try Transformer-based models

📎 Project Files
📁 Project Folder
 ├── imdb_rnn.py               # training & evaluation script
 ├── simple_rnn_imdb.h5         # saved trained model
 └── README.md                  # documentation

# import numpy as np
# import tensorflow as tf
# # from tensorflow.keras.datasets import imdb
# max_features =1000
# tf.keras.datasets.imdb.load_data(num_words =max_features)
# (X_train,y_train),(X_test,y_test),= tf.keras.datasets.imdb.load_data(num_words =max_features)

# print(f"Training data shape: {len(X_train)},Training data shape: {len(y_train)}")
# print(f"Testing data shape: {len(X_test)},Testing data shape: {len(y_test)}")

# X = np.concatenate((X_train,X_test),axis=0)
# y = np.concatenate((y_train,y_test),axis=0)

# split_index = int(0.8 * len(X))

# X_train = X[:split_index]
# y_train = y[:split_index]

# X_test = X[split_index:]
# y_test = y[split_index:]

# print(f"Training samples: {len(X_train)}")
# print(f"Testing samples: {len(X_test)}")

# print(X_train[0])
# print(y_train[0])


# # from tf.keras.preprocessing import sequence

# max_len = 300

# X_train = tf.keras.preprocessing.sequence.pad_sequences(X_train,maxlen = max_len)
# X_test = tf.keras.preprocessing.sequence.pad_sequences(X_test,maxlen = max_len)

# print(X_train.shape)

# # import tensorflow.keras.models import Sequential
# # from tensorflow.keras.layers import Embedding , SimpleRNN,Dense
# model = tf.keras.models.Sequential()

# model.add(tf.keras.layers.Embedding(input_dim = max_features,output_dim =128))

# model.add(tf.keras.layers.SimpleRNN(128,activation='tanh'))
# model.add(tf.keras.layers.Dense(1,activation='sigmoid'))

# model.compile(
#     optimizer='adam',
#     loss='binary_crossentropy',
#     metrics = ['accuracy']
# )

# model.summary()

# # from tensorflow.keras.callbacks import EarlyStopping

# earlystopping = tf.keras.callbacks.EarlyStopping(
#     monitor='val_loss',
#     patience=5,
#     restore_best_weights=True
# )

# history = model.fit(
#     X_train,
#     y_train,
#     epoch = 14,
#     batch_size=32,
#     validation_split=0.2,
#     callbacks=[earlystopping]
# )

# import matplotlib.pyplot as plt
# accuracy = history.history['accuracy']
# val_accuracy = history.history['val_accuracy']
# loss = history.history['loss']
# val_loss = history.history['val_loss']

# import matplotlib.pyplot as plt

# epochs = range(1, len(accuracy) + 1)
# plt.figure(figsize=(7,4))
# plt.plot(epochs, accuracy, color='blue', marker='o', label='Training Accuracy')
# plt.plot(epochs, val_accuracy, color='green', marker='s', label='Validation Accuracy')

# plt.xlabel("Epochs")
# plt.ylabel("Accuracy")
# plt.title("Training vs Validation Accuracy")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()


# plt.figure(figsize=(7,4))
# plt.plot(epochs,loss,color='red',marker='o',label='Training loss')
# plt.plot(epochs,val_loss,color='green',marker='s',label='Validation Loss')

# plt.xlabel("Epochs")
# plt.ylabel("Loss")
# plt.title("Training vs Validation Loss")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()


# model.save("simple_rnnn_imdb.h5")
# model.summary()


# test_loss,test_accuracy = model.evaluate(X_test,y_test)

# print(f"test loss: {test_loss}")
# print(f"test accuracy: {test_accuracy}")

# sample_review = X_test[1]
# print(sample_review)
# len(sample_review)
# len(sample_review.reshape(1,-1))

# prediction  = model.predict(sample_review.reshape(1,-1))

# sentiment = 'Positive' if prediction[0][0] >0.5 else 'Negative'

# print("predicted Sentiment: ",sentiment)
# print("predicted Score: ",prediction[0][0])
# print("Actual Label:","Positive" if y_test[0]==1 else 'Negative')












import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# --------------------------
# 1. Load Dataset
# --------------------------
max_features = 1000  # Vocabulary size (top 1000 words)

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=max_features)

print(f"Training samples: {len(X_train)}, Labels: {len(y_train)}")
print(f"Testing samples:  {len(X_test)}, Labels: {len(y_test)}")

# --------------------------
# 2. Combine + Custom Split (Optional)
# --------------------------
X = np.concatenate((X_train, X_test), axis=0)
y = np.concatenate((y_train, y_test), axis=0)

split_index = int(0.8 * len(X))

X_train = X[:split_index]
y_train = y[:split_index]

X_test = X[split_index:]
y_test = y[split_index:]

print(f"Custom train samples: {len(X_train)}")
print(f"Custom test samples : {len(X_test)}")

# --------------------------
# 3. Padding Sequences
# --------------------------
max_len = 300

X_train = tf.keras.preprocessing.sequence.pad_sequences(X_train, maxlen=max_len)
X_test = tf.keras.preprocessing.sequence.pad_sequences(X_test, maxlen=max_len)

print("Shape after padding: ", X_train.shape)

# --------------------------
# 4. Build Simple RNN Model
# --------------------------
model = tf.keras.models.Sequential()

model.add(tf.keras.layers.Embedding(input_dim=max_features, output_dim=128))
model.add(tf.keras.layers.SimpleRNN(128, activation='tanh'))
model.add(tf.keras.layers.Dense(1, activation='sigmoid'))

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# --------------------------
# 5. Early Stopping
# --------------------------
earlystopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# --------------------------
# 6. Train Model
# --------------------------
history = model.fit(
    X_train,
    y_train,
    epochs=14,
    batch_size=32,
    validation_split=0.2,
    callbacks=[earlystopping]
)

# --------------------------
# 7. Plot Accuracy and Loss
# --------------------------
accuracy = history.history['accuracy']
val_accuracy = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(1, len(accuracy) + 1)

plt.figure(figsize=(7,4))
plt.plot(epochs_range, accuracy, label='Training Accuracy', marker='o')
plt.plot(epochs_range, val_accuracy, label='Validation Accuracy', marker='s')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(7,4))
plt.plot(epochs_range, loss, label='Training Loss', marker='o')
plt.plot(epochs_range, val_loss, label='Validation Loss', marker='s')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --------------------------
# 8. Save Model
# --------------------------
model.save("simple_rnn_imdb.h5")
print("\nModel Saved Successfully!\n")

# --------------------------
# 9. Evaluate on Test Set
# --------------------------
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"\nTest Loss: {test_loss}")
print(f"Test Accuracy: {test_accuracy}")

# --------------------------
# 10. Predict Sample Sentence
# --------------------------
sample_review = X_test[1]
prediction = model.predict(sample_review.reshape(1, -1))

sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

print("\n--- Prediction Result ---")
print("Predicted Sentiment:", sentiment)
print("Predicted Score:", prediction[0][0])
print("Actual Label:", "Positive" if y_test[1] == 1 else "Negative")








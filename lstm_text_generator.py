import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import re

TEXT_FILE = "shakespeare.txt"
SEQ_LENGTH = 40
BATCH_SIZE = 64
EPOCHS = 25
MODEL_PATH = "text_generator_lstm.h5"


print("Reading text file...")

with open(TEXT_FILE, "r", encoding="utf-8") as file:
    text = file.read().lower()

# Keep only useful characters (basic cleanup)
text = re.sub(r"[^a-z0-9\s\.\,\!\?\;\:\'\"]+", "", text)

print(f"Characters loaded: {len(text)}")

chars = sorted(set(text))
vocab_size = len(chars)

print(f"Unique characters: {vocab_size}")

char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for c, i in char_to_idx.items()}

encoded_text = np.array([char_to_idx[c] for c in text])



X, y = [], []

for i in range(len(encoded_text) - SEQ_LENGTH):
    X.append(encoded_text[i:i + SEQ_LENGTH])
    y.append(encoded_text[i + SEQ_LENGTH])

X = np.array(X)
y = tf.keras.utils.to_categorical(y, num_classes=vocab_size)

print(f"Total sequences created: {X.shape[0]}")


split_point = int(0.8 * len(X))
X_train, X_val = X[:split_point], X[split_point:]
y_train, y_val = y[:split_point], y[split_point:]



model = Sequential()
model.add(Embedding(vocab_size, 128, input_length=SEQ_LENGTH))
model.add(LSTM(256))
model.add(Dropout(0.2))
model.add(Dense(vocab_size, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()



callbacks = [
    EarlyStopping(monitor="val_loss", patience=3),
    ModelCheckpoint(MODEL_PATH, save_best_only=True)
]

print("Starting training...")

model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks
)



def generate_text(model, seed_text, length=300, temperature=1.0):
    generated_text = seed_text.lower()

    for _ in range(length):
        recent_text = generated_text[-SEQ_LENGTH:]
        encoded = [char_to_idx.get(c, 0) for c in recent_text]

        if len(encoded) < SEQ_LENGTH:
            encoded = [0] * (SEQ_LENGTH - len(encoded)) + encoded

        encoded = np.array(encoded).reshape(1, -1)

        predictions = model.predict(encoded, verbose=0)[0]

        # Apply temperature sampling
        predictions = np.log(predictions + 1e-8) / temperature
        probabilities = np.exp(predictions) / np.sum(np.exp(predictions))

        next_index = np.random.choice(len(probabilities), p=probabilities)
        generated_text += idx_to_char[next_index]

    return generated_text


print("\n--- SAMPLE OUTPUT 1 ---\n")
print(generate_text(model, "to be or not to be", temperature=0.8))

print("\n--- SAMPLE OUTPUT 2 ---\n")
print(generate_text(model, "love is", temperature=1.0))

print("\n--- SAMPLE OUTPUT 3 ---\n")
print(generate_text(model, "the king", temperature=1.2))

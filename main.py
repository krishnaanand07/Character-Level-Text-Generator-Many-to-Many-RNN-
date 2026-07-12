
# Character Generator using RNN
 

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Read Dataset

with open("train.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("\nDataset Preview:\n")
print(text[:300])

# Vocabulary

vocab = sorted(set(text))

vocab_size = len(vocab)

print("\nVocabulary Size :", vocab_size)

char_to_idx = {u:i for i,u in enumerate(vocab)}

idx_to_char = np.array(vocab)

text_as_int = np.array([char_to_idx[c] for c in text])

print("\nFirst 30 encoded characters:\n")
print(text_as_int[:30])

# Create Dataset

seq_length = 50

char_dataset = tf.data.Dataset.from_tensor_slices(text_as_int)

sequences = char_dataset.batch(
    seq_length + 1,
    drop_remainder=True
)

# Split Input & Target

def split_input_target(chunk):

    input_text = chunk[:-1]

    target_text = chunk[1:]

    return input_text, target_text

dataset = sequences.map(split_input_target)

# Shuffle

BUFFER_SIZE = 10000

BATCH_SIZE = 64

dataset = (
    dataset
    .shuffle(BUFFER_SIZE)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

# Build Model

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(None,)),

    tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=128
    ),

    tf.keras.layers.SimpleRNN(
        256,
        return_sequences=True
    ),

    tf.keras.layers.Dense(vocab_size)

])

model.summary()

# Compile

loss = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=True
)

model.compile(

    optimizer="adam",

    loss=loss

)

# Train

history = model.fit(

    dataset,

    epochs=100

)

# Plot Loss

plt.plot(history.history["loss"])

plt.title("Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.grid(True)

plt.show()

# Text Generation

start_string = "deep"

temperature = 0.8

input_eval = [char_to_idx[s] for s in start_string]

generated = []

num_generate = 300

for i in range(num_generate):

    input_tensor = tf.expand_dims(input_eval, 0)

    predictions = model(input_tensor)

    predictions = predictions[:, -1, :]

    predictions = predictions / temperature

    predicted_id = tf.random.categorical(
        predictions,
        num_samples=1
    )[0, 0].numpy()

    generated.append(idx_to_char[predicted_id])

    input_eval.append(predicted_id)

    # Keep only last seq_length characters
    if len(input_eval) > seq_length:
        input_eval = input_eval[-seq_length:]

print("\n==========================")
print("Generated Text")
print("==========================\n")

print(start_string + "".join(generated))
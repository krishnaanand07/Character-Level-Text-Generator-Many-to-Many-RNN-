# Character Generator using Simple RNN (Many-to-Many)

## Overview

This project implements a **Character-Level Text Generator** using a **Many-to-Many Recurrent Neural Network (Simple RNN)** in TensorFlow/Keras.

The model learns character sequences from a text file and generates new text by predicting the next character repeatedly.

This project is designed to help understand the internal architecture of a Many-to-Many RNN rather than achieve state-of-the-art text generation.

---

# RNN Architecture

```text
Input Characters
        │
        ▼
Integer Encoding
        │
        ▼
Embedding Layer
        │
        ▼
SimpleRNN (return_sequences=True)
        │
        ▼
Hidden State at Every Time Step
        │
        ▼
Dense Layer
        │
        ▼
Next Character Prediction
```

Unlike a Many-to-One RNN (such as Spam Detection), this model predicts an output for **every input character**, making it a **Many-to-Many architecture**.

---

# Project Structure

```
CharacterGenerator/

│── train.txt          # Training text
│── main.py            # Model implementation
│── README.md          # Project documentation
```

---

# Features

* Character-level text generation
* Many-to-Many RNN architecture
* TensorFlow/Keras implementation
* Embedding Layer
* SimpleRNN Layer
* Dense Output Layer
* Text generation using temperature sampling
* Training loss visualization

---

# Technologies Used

* Python
* TensorFlow
* NumPy
* Matplotlib

---

# Dataset

The model is trained on a plain text file named:

```
train.txt
```

Each character is treated as a training example.

Examples:

```
Artificial intelligence is changing the world.
Machine learning helps computers learn from data.
Deep learning uses neural networks.
```

Larger datasets produce significantly better generated text.

---

# Data Preprocessing

The preprocessing pipeline consists of:

1. Read text file
2. Create vocabulary
3. Character-to-index mapping
4. Convert text into integer sequences
5. Create fixed-length input sequences
6. Create target sequences by shifting one character

Example:

```
Input  : hello
Target : ello!
```

---

# Model Architecture

```
Input Layer
        │
        ▼
Embedding Layer
        │
        ▼
SimpleRNN
(return_sequences=True)
        │
        ▼
Dense Layer
        │
        ▼
Character Prediction
```

### Layer Details

### Embedding

Converts each character into a dense vector representation.

Example:

```
h

↓

[0.15, -0.24, 0.82, ...]
```

---

### SimpleRNN

Processes the sequence one character at a time while maintaining a hidden state.

```
h1 → h2 → h3 → h4 → h5
```

Each hidden state remembers information from previous characters.

---

### Dense Layer

Predicts the probability of every possible next character.

Output Shape:

```
(batch_size, sequence_length, vocabulary_size)
```

---

# Training

Loss Function

```
SparseCategoricalCrossentropy
```

Optimizer

```
Adam
```

Training Process

```
Forward Pass
      ↓
Loss Calculation
      ↓
Backpropagation Through Time (BPTT)
      ↓
Weight Update
```

---

# Text Generation

The generation process works as follows:

1. Provide a starting string.
2. Convert it into integer indices.
3. Predict the next character.
4. Append the predicted character.
5. Repeat until the required length is reached.

Example:

```
Input

deep

↓

Generated

deep learning is becoming more powerful every year...
```

---

# Output Example

```
Generated Text

deep learning is changing the world through artificial intelligence and machine learning...
```

The quality of generated text depends on:

* Dataset size
* Number of epochs
* Sequence length
* Temperature value

---

# Hyperparameters

| Parameter           | Value |
| ------------------- | ----: |
| Sequence Length     |    50 |
| Embedding Dimension |   128 |
| RNN Units           |   256 |
| Batch Size          |    64 |
| Epochs              |   100 |
| Optimizer           |  Adam |

---

# Learning Outcomes

This project demonstrates:

* Character-level text generation
* Many-to-Many RNN architecture
* Embedding layer
* Hidden state propagation
* Sequence prediction
* Backpropagation Through Time (BPTT)
* TensorFlow implementation of recurrent neural networks

---

# Future Improvements

* Replace SimpleRNN with LSTM
* Replace SimpleRNN with GRU
* Train on larger datasets
* Save and reload trained models
* Add model checkpoints
* Generate longer text samples
* Compare RNN, LSTM, and GRU performance

---

# Conclusion

This project provides a practical implementation of a **Many-to-Many Recurrent Neural Network** for character-level text generation. It demonstrates how sequential information is processed through hidden states and how an RNN learns to predict the next character in a sequence.

It serves as a strong foundation before exploring advanced recurrent architectures such as **LSTM** and **GRU**, and eventually Transformer-based language models.

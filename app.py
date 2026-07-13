import streamlit as st
import tensorflow as tf
import numpy as np
import os
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Character Generator RNN",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-title {
        font-size: 3em;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 10px;
    }
    .section-header {
        font-size: 1.5em;
        font-weight: bold;
        color: #ff7f0e;
        margin-top: 20px;
        margin-bottom: 10px;
    }
    .generated-text {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
        font-family: monospace;
        font-size: 1.1em;
    }
    </style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<div class="main-title">✨ Character Generator using RNN</div>', unsafe_allow_html=True)
st.markdown("""
This app uses a **Many-to-Many RNN (Simple RNN)** to generate text character by character.
The model learns patterns from the training text and creates new text based on a seed phrase.
""")

# Sidebar configuration
st.sidebar.markdown('<div class="section-header">⚙️ Configuration</div>', unsafe_allow_html=True)

# Model loading
@st.cache_resource
def load_model():
    """Load the trained model"""
    model_path = "character_generator_model.h5"
    
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        return model, True
    else:
        return None, False

@st.cache_resource
def load_vocabulary():
    """Load vocabulary from training text"""
    if os.path.exists("train.txt"):
        with open("train.txt", "r", encoding="utf-8") as f:
            text = f.read()
        
        vocab = sorted(set(text))
        char_to_idx = {u: i for i, u in enumerate(vocab)}
        idx_to_char = np.array(vocab)
        
        return char_to_idx, idx_to_char, True
    else:
        return None, None, False

# Load model and vocabulary
model, model_loaded = load_model()
char_to_idx, idx_to_char, vocab_loaded = load_vocabulary()

# Check if model is loaded
if not model_loaded:
    st.warning("⚠️ Model not found! Please train the model first by running `main.py`")
    st.info("The model should be saved as `character_generator_model.h5` in the project directory.")
    st.stop()

if not vocab_loaded:
    st.warning("⚠️ Training text not found! Please ensure `train.txt` exists in the project directory.")
    st.stop()

# Display model information
with st.sidebar:
    st.markdown("**Model Information:**")
    st.text(f"Vocabulary Size: {len(idx_to_char)}")
    st.text(f"Model Parameters: {model.count_params():,}")

# Generation parameters
st.sidebar.markdown('<div class="section-header">🎛️ Generation Parameters</div>', unsafe_allow_html=True)

seed_text = st.sidebar.text_input(
    "Seed Text",
    value="Hello",
    help="Starting text for generation"
)

num_generate = st.sidebar.slider(
    "Characters to Generate",
    min_value=10,
    max_value=500,
    value=100,
    step=10,
    help="Number of characters to generate"
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.1,
    max_value=2.0,
    value=1.0,
    step=0.1,
    help="Lower values = more deterministic, Higher values = more random"
)

top_k = st.sidebar.checkbox(
    "Use Top-K Sampling",
    value=False,
    help="If enabled, only sample from top K most likely characters"
)

top_k_value = st.sidebar.slider(
    "Top-K Value",
    min_value=1,
    max_value=50,
    value=10,
    step=1,
    disabled=not top_k
) if top_k else 10

# Generation function
def generate_text(seed_text, num_generate, temperature=1.0, top_k=None):
    """Generate text using the trained model"""
    
    # Check if seed text is valid
    for char in seed_text:
        if char not in char_to_idx:
            return None, f"Invalid character '{char}' in seed text. Not in vocabulary."
    
    # Convert seed text to indices
    input_indices = [char_to_idx[c] for c in seed_text]
    generated_text = seed_text
    
    # Generate characters
    for _ in range(num_generate):
        # Reshape input for model
        x = np.array([input_indices[-1:]]).reshape(1, 1)
        
        # Get predictions
        logits = model.predict(x, verbose=0)
        logits = logits[0, -1, :] / temperature
        
        # Apply top-k sampling if enabled
        if top_k is not None:
            top_k_indices = np.argsort(logits)[-top_k:]
            logits = np.full_like(logits, -np.inf)
            logits[top_k_indices] = logits[top_k_indices]
        
        # Convert logits to probabilities
        probabilities = tf.nn.softmax(logits).numpy()
        
        # Sample next character
        predicted_idx = np.random.choice(len(probabilities), p=probabilities)
        predicted_char = idx_to_char[predicted_idx]
        
        generated_text += predicted_char
        input_indices.append(predicted_idx)
    
    return generated_text, None

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="section-header">📝 Text Generation</div>', unsafe_allow_html=True)

with col2:
    generate_button = st.button("🚀 Generate Text", use_container_width=True)

# Generate text on button click or when parameters change
if generate_button:
    with st.spinner("Generating text..."):
        generated_text, error = generate_text(
            seed_text,
            num_generate,
            temperature=temperature,
            top_k=top_k_value if top_k else None
        )
    
    if error:
        st.error(f"❌ Error: {error}")
    else:
        st.markdown('<div class="generated-text">', unsafe_allow_html=True)
        st.write(generated_text)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Display statistics
        st.markdown("### 📊 Generation Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Seed Length", len(seed_text))
        with col2:
            st.metric("Generated Length", len(generated_text) - len(seed_text))
        with col3:
            st.metric("Total Length", len(generated_text))

# Information section
with st.expander("ℹ️ About This App", expanded=False):
    st.markdown("""
    ### How It Works
    
    1. **Training**: The model learns character patterns from `train.txt`
    2. **Encoding**: Characters are converted to numerical indices
    3. **RNN Processing**: The SimpleRNN processes sequences and predicts next characters
    4. **Generation**: Starting from a seed text, the model generates one character at a time
    
    ### Parameters Explained
    
    - **Seed Text**: The starting phrase for text generation
    - **Characters to Generate**: How many characters to generate after the seed
    - **Temperature**: Controls randomness
      - Low (0.1-0.5): More predictable, follows learned patterns closely
      - Medium (0.8-1.2): Balanced
      - High (1.5-2.0): More creative, more random choices
    - **Top-K Sampling**: Only considers the K most likely characters at each step
    
    ### Model Architecture
    
    ```
    Input → Embedding → SimpleRNN → Dense → Output
    ```
    
    This is a **Many-to-Many RNN** where each input character produces an output prediction.
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.9em;'>
    Character Generator RNN | Built with Streamlit & TensorFlow
</div>
""", unsafe_allow_html=True)

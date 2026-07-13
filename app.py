import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Input
import numpy as np
import matplotlib.pyplot as plt

# Page config MUST be the first Streamlit command
st.set_page_config(page_title="RNN Text Generator", page_icon="✨", layout="wide")

# Custom CSS for a premium look
st.markdown("""
<style>
    /* Add a subtle gradient to the title */
    .title-text {
        background: -webkit-linear-gradient(45deg, #FF4B2B, #FF416C);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3em;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .subtitle-text {
        font-size: 1.2em;
        color: #888;
        margin-bottom: 2em;
    }
    /* Style the generate button to stand out */
    .stButton>button {
        border-radius: 8px;
        font-size: 18px;
        height: 50px;
        font-weight: 600;
        border: 2px solid #FF416C;
        color: #FF416C;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #FF416C;
        color: white;
        border: 2px solid #FF416C;
    }
</style>
""", unsafe_allow_html=True)

# Set random seed for reproducibility
tf.random.set_seed(42)
np.random.seed(42)

st.markdown('<div class="title-text">✨ AI Character Generator</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">A Many-to-Many Recurrent Neural Network built with TensorFlow & Keras</div>', unsafe_allow_html=True)

# Default training text
default_text = """The quick brown fox jumps over the lazy dog. 
To be or not to be, that is the question.
All that glitters is not gold.
A journey of a thousand miles begins with a single step."""

# --- SIDEBAR (Hyperparameters) ---
with st.sidebar:
    st.header("⚙️ Model Config")
    st.markdown("Fine-tune the neural network parameters below.")
    st.divider()
    
    seq_len = st.slider("Sequence Length", 5, 50, 10, help="Number of characters the model looks back to predict the next one.")
    hidden_size = st.slider("Hidden Units", 16, 256, 64, help="Complexity of the model's memory.")
    num_layers = st.slider("RNN Layers", 1, 3, 1, help="Depth of the neural network.")
    
    st.divider()
    st.subheader("Training Params")
    epochs = st.slider("Epochs", 10, 500, 100)
    learning_rate = st.number_input("Learning Rate", value=0.01, step=0.005, format="%.4f")
    
    st.divider()
    st.caption("Built with Streamlit & TensorFlow")

# --- MODEL DEFINITION ---
def build_model(vocab_size, hidden_size, num_layers, batch_size):
    model = Sequential()
    model.add(Input(batch_shape=[batch_size, None]))
    model.add(Embedding(vocab_size, hidden_size))
    for _ in range(num_layers):
        model.add(SimpleRNN(hidden_size, return_sequences=True, stateful=True))
    model.add(Dense(vocab_size))
    return model

# --- MAIN LAYOUT ---
col1, col2 = st.columns([1, 1.2], gap="large")

with col1:
    st.subheader("📝 Training Data")
    text = st.text_area("Provide text for the AI to learn its style:", default_text, height=250)
    st.markdown("<br>", unsafe_allow_html=True) # spacer
    train_clicked = st.button("🚀 Train Model & Generate", use_container_width=True)

with col2:
    st.subheader("📊 Output & Analytics")
    output_container = st.container()
    
if train_clicked:
    if not text.strip():
        st.toast("Please provide some training text!", icon="⚠️")
        st.error("Training text cannot be empty.")
    else:
        # Preprocessing
        chars = sorted(list(set(text)))
        vocab_size = len(chars)
        char2int = {ch: i for i, ch in enumerate(chars)}
        int2char = {i: ch for i, ch in enumerate(chars)}
        encoded = np.array([char2int[ch] for ch in text])
        
        with output_container:
            # Display metrics in columns nicely
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Characters", len(text))
            m2.metric("Unique Characters", vocab_size)
            m3.metric("Sequence Length", seq_len)
            
            st.divider()
            
            st.markdown("#### 🔄 Training Progress")
            progress_bar = st.progress(0)
            status_text = st.empty()
            
        # Prepare dataset for many-to-many
        def get_batches(arr, seq_len):
            batch_size = 1 # Using batch size 1 for simplicity in stateful training
            n_batches = len(arr) // (batch_size * seq_len)
            arr = arr[:n_batches * batch_size * seq_len + 1]
            
            for n in range(0, arr.shape[0] - seq_len, seq_len):
                x = arr[n:n+seq_len]
                y = arr[n+1:n+seq_len+1]
                yield x, y

        # Build and compile the model
        model = build_model(vocab_size, hidden_size, num_layers, batch_size=1)
        loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss=loss_fn)
        
        # Training Loop
        history = []
        for epoch in range(epochs):
            for layer in model.layers:
                if hasattr(layer, 'reset_state'):
                    layer.reset_state()
            epoch_loss = 0
            steps = 0
            
            for x, y in get_batches(encoded, seq_len):
                if len(x) != seq_len or len(y) != seq_len:
                    continue
                    
                x_in = np.expand_dims(x, axis=0) # shape: (1, seq_len)
                y_in = np.expand_dims(y, axis=0) # shape: (1, seq_len)
                
                loss = model.train_on_batch(x_in, y_in)
                epoch_loss += loss
                steps += 1
                
            avg_loss = epoch_loss / steps if steps > 0 else 0
            history.append(avg_loss)
            
            if steps > 0:
                status_text.markdown(f"**Epoch:** `{epoch+1}/{epochs}` &nbsp;&nbsp;|&nbsp;&nbsp; **Loss:** `{avg_loss:.4f}`")
            progress_bar.progress((epoch + 1) / epochs)
            
        with output_container:
            st.toast("Training Complete!", icon="✅")
            
            # Plot training loss elegantly
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.plot(history, color="#FF416C", linewidth=2)
            ax.set_title('Model Loss over Time', fontsize=10, color='gray')
            ax.set_xlabel('Epochs', fontsize=9, color='gray')
            ax.set_ylabel('Loss', fontsize=9, color='gray')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(colors='gray')
            fig.patch.set_alpha(0.0) # Transparent background
            ax.patch.set_alpha(0.0)
            st.pyplot(fig)
            
            st.divider()
            st.markdown("#### ✨ Generated Text")
        
        # Generation
        def generate_text(model, start_string, num_generate):
            input_eval = [char2int[s] for s in start_string]
            input_eval = tf.expand_dims(input_eval, 0)

            text_generated = []
            for layer in model.layers:
                if hasattr(layer, 'reset_state'):
                    layer.reset_state()

            for _ in range(num_generate):
                predictions = model(input_eval)
                predictions = tf.squeeze(predictions, 0)
                predicted_id = tf.random.categorical(predictions, num_samples=1)[-1, 0].numpy()
                
                input_eval = tf.expand_dims([predicted_id], 0)
                text_generated.append(int2char[predicted_id])

            return (start_string + ''.join(text_generated))

        # Try a seed from the text
        seed = text[:5] if len(text) >= 5 else text
        gen_text = generate_text(model, start_string=seed, num_generate=200)
        
        with output_container:
            st.info(f"**{gen_text}**")
            

# ✨ AI Character Generator (Many-to-Many RNN)

A modern, interactive character-level text generator built using **TensorFlow/Keras** and **Streamlit**. 

This application demonstrates how a recurrent neural network (RNN) processes sequences of characters using a **many-to-many architecture** to learn the structure of text and generate new, similar text based on a given seed.

## 🌟 Features

- **Modern Streamlit UI**: A clean, wide-layout interface featuring custom CSS, intuitive sliders, and responsive design.
- **Dynamic Training**: Train the model in real-time directly from your browser.
- **Live Loss Tracking**: Uses `matplotlib` to render an elegant training loss graph once the model completes its training epochs.
- **Customizable Architecture**: 
  - Change the Sequence Length
  - Adjust the number of Hidden Units
  - Stack multiple RNN Layers
  - Modify the Epochs and Learning Rate

## 🛠️ Prerequisites

Make sure you have Python installed. The project relies on the following major libraries:
- `streamlit`
- `tensorflow`
- `numpy`
- `matplotlib`

## 🚀 Installation & Setup

1. **Clone or Download** the repository.
2. **Navigate** to the project directory in your terminal:
   ```bash
   cd "RNN(many to many)"
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 How to Run

Start the Streamlit application by running:
```bash
streamlit run app.py
```

The app will open automatically in your default web browser (usually at `http://localhost:8501`).

## 🧠 How it Works

1. **Provide Text**: Enter any block of text you want the model to learn from. 
2. **Configure Parameters**: Use the sidebar to tweak hyperparameters like sequence length or hidden units.
3. **Train & Generate**: Click the "Train Model & Generate" button. The app will preprocess the text, train the stateful RNN, display metrics, plot the loss, and finally output generated text using the learned weights!

## 📜 License

Feel free to use and modify this code for educational and personal projects!

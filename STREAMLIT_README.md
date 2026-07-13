# How to Run the Streamlit App

## Prerequisites

1. **Train the model first** by running:
   ```bash
   python main.py
   ```
   This will create the trained model file: `character_generator_model.h5`

## Installation

1. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the App

1. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Open your browser to the URL shown (typically `http://localhost:8501`)

## Features

- **Interactive Text Generation**: Enter a seed phrase and generate new text
- **Adjustable Parameters**:
  - Number of characters to generate (10-500)
  - Temperature control (0.1-2.0) for controlling randomness
  - Top-K sampling for more controlled generation
- **Real-time Statistics**: See generation metrics
- **Model Information**: View vocabulary size and model parameters
- **Educational**: Learn how Many-to-Many RNNs work

## Tips for Best Results

- Start with short seed phrases (3-10 characters)
- Use temperature around 0.8-1.2 for balanced generation
- Lower temperature (0.3-0.5) for more predictable text
- Higher temperature (1.5+) for more creative/varied output
- Try different seed phrases to explore model capabilities

## Troubleshooting

- **Model not found**: Ensure you've trained the model by running `main.py`
- **Invalid character error**: Make sure seed text contains only characters from training data
- **Slow generation**: Consider reducing the number of characters to generate

## File Structure

```
RNN(many to many)/
├── main.py                    # Model training script
├── app.py                     # Streamlit application
├── requirements.txt           # Python dependencies
├── train.txt                  # Training text data
├── character_generator_model.h5  # Trained model (generated after running main.py)
└── README.md                  # Project documentation
```

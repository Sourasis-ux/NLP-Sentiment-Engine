# 🧠 NLP Sentiment Engine

An end-to-end binary sentiment classification pipeline built with **TensorFlow/Keras** and deployed via **Streamlit**. Trained on 25,000 labeled movie reviews, the application classifies arbitrary user text (movie reviews, tweets, or short messages) as **Positive** or **Negative** with real-time confidence scores.

---

## 🏗️ Model Architecture & Engineering Highlights

Instead of using a heavyweight recurrent or transformer backbone for low-latency CPU inference, this model uses a compact **160,289-parameter** neural network designed for fast embedding extraction:

* **Tokenization (`vocab_size = 10,000`):** Fits a Keras `Tokenizer` with an `<OOV>` token to map raw text into integer sequences while gracefully handling unseen words.
* **Embedding + Global Max Pooling:**
  * `Input(shape=(120,))`
  * `Embedding(input_dim=10000, output_dim=16)` — learns dense 16-dimensional word representations.
  * `GlobalMaxPooling1D()` — extracts the strongest sentiment-bearing feature activations across the 120-token window while naturally ignoring zero-padded positions.
  * `Dense(16, activation='relu')` → `Dense(1, activation='sigmoid')`
* **Training Performance:** Compiled with `adam` and `binary_crossentropy`, reaching **97.84% training accuracy** (`0.0712` loss) across 10 epochs on 25,000 reviews.
* **Inference-Time "Echo Padding" (`app.py`):** Short inputs (e.g., 3–6 word tweets) padded with trailing zeros can under-activate pooling layers. At inference time, `app.py` repeats short tokenized sequences across the 120-token input window (`(raw_sequence * repeats)[:120]`) and explicitly catches 100% out-of-vocabulary inputs before running `model.predict()`.

---

## 📂 Repository Structure

```text
NLP-Sentiment-Engine/
├── app.py                  # Streamlit web application for real-time sentiment inference
├── main.ipynb              # Tokenization experiments, model training, evaluation & serialization
├── sentiment_model.keras   # Trained TensorFlow/Keras model artifact
├── tokenizer.pickle        # Serialized Keras Tokenizer (10,000-word vocabulary)
└── requirements.txt        # Python dependencies
```

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Sourasis-ux/NLP-Sentiment-Engine.git](https://github.com/Sourasis-ux/NLP-Sentiment-Engine.git)
   cd NLP-Sentiment-Engine
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 🔄 Retraining the Model

Open `main.ipynb` to inspect the tokenization walkthrough, train the `Sequential` model on `train_data (1).csv`, evaluate predictions on `test_data (1).csv`, and export updated `sentiment_model.keras` and `tokenizer.pickle` artifacts.

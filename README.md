# Spam Email & Message Detector

A machine learning web application built with **scikit-learn** and **Streamlit** to classify messages as **Spam** or **Ham** using TF-IDF features and a calibrated `LinearSVC` model.

## Dataset
- **SMS Spam Collection (`spam.csv`)**: 5,572 messages initially, cleaned to 5,169 unique messages (`ham` and `spam`).

## Model Performance
Evaluated on an 80/20 stratified split (1,034 test samples):
- **LinearSVC**: Accuracy `0.9836`, Spam Precision `0.9453`, Spam Recall `0.9237`, Spam F1-Score `0.9344`.

## Project Structure
- `app.py`: Streamlit web application interface.
- `model/preprocess.py`: Text cleaning function (`clean_text`).
- `model/predict.py`: Model and vectorizer loading and inference logic.
- `model/spam_model.pkl` & `model/tfidf_vectorizer.pkl`: Exported model and TF-IDF vectorizer.
- `notebook/spam_detection.ipynb`: Exploration, preprocessing, training, and evaluation notebook.
- `data/spam.csv`: Dataset file.

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
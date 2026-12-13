from pathlib import Path
import joblib
from model.preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

_model = None
_vectorizer = None


def _load_artifacts():
    global _model, _vectorizer
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    if _vectorizer is None:
        _vectorizer = joblib.load(VECTORIZER_PATH)
    return _model, _vectorizer


def inference(text: str) -> dict:
    model, vectorizer = _load_artifacts()
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])

    pred_class = int(model.predict(features)[0])
    label = "Spam" if pred_class == 1 else "Ham"

    confidence = None
    probabilities = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        probabilities = {
            "Ham": float(probs[0]),
            "Spam": float(probs[1]),
        }
        confidence = float(probs[pred_class])

    matched_terms = []
    feature_names = vectorizer.get_feature_names_out()
    nonzero_indices = features.nonzero()[1]
    for idx in nonzero_indices[:8]:
        matched_terms.append(str(feature_names[idx]))

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": probabilities,
        "matched_terms": matched_terms,
        "cleaned_text": cleaned,
    }
import streamlit as st
from model.predict import inference

st.set_page_config(page_title="Spam Email Detector", page_icon="📧", layout="centered")

st.title("Spam Email & Message Detector")
st.write("Enter a message or email text below to classify it as Spam or Ham.")

samples = {
    "": "",
    "Spam Sample": "CONGRATULATIONS! You won a free $1000 gift card. Click http://example.com now to claim your prize!",
    "Ham Sample": "Hi Sarah, are we still meeting at 4 PM today to review the project slides?",
}

selected_sample = st.selectbox("Or load a sample message:", list(samples.keys()))
default_text = samples[selected_sample] if selected_sample else ""

message_input = st.text_area(
    "Message / Email Content",
    value=default_text,
    height=150,
    placeholder="Paste or type your message here...",
)

if st.button("Predict", type="primary"):
    if not message_input.strip():
        st.warning("Please enter some text before clicking Predict.")
    else:
        try:
            result = inference(message_input)
            label = result["label"]
            confidence = result["confidence"]

            if label == "Spam":
                st.error(f"Prediction: {label}")
            else:
                st.success(f"Prediction: {label}")

            if confidence is not None:
                st.metric("Confidence", f"{confidence * 100:.2f}%")

            if result["probabilities"]:
                st.write("Class Probabilities:")
                st.json({k: round(v * 100, 2) for k, v in result["probabilities"].items()})

            if result["matched_terms"]:
                st.caption("Detected vocabulary tokens: " + ", ".join(result["matched_terms"]))
        except FileNotFoundError:
            st.error("Model files not found. Run the training notebook first to export spam_model.pkl and tfidf_vectorizer.pkl.")
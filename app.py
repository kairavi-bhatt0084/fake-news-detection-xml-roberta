import os
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="Fake News Detector")
st.title("Fake News Detection System")
st.caption("Multilingual classifier demo (English, Hindi, Arabic)")

MODEL_DIR = "models/xlm_roberta_fake"
BASE_MODEL = "xlm-roberta-base"


@st.cache_resource
def load_classifier():
    source = MODEL_DIR if os.path.exists(os.path.join(MODEL_DIR, "config.json")) else BASE_MODEL
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source).to(device).eval()
    return tokenizer, model, device, source


text = st.text_area("Enter a news headline or statement")

if st.button("Predict"):
    cleaned = text.strip()
    if not cleaned:
        st.warning("Please enter some text first.")
    else:
        tokenizer, model, device, source = load_classifier()
        enc = tokenizer(
            cleaned,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1).squeeze(0).cpu().tolist()

        fake_prob = probs[1] if len(probs) > 1 else probs[0]
        if fake_prob >= 0.5:
            st.error(f"Prediction: FAKE NEWS ({fake_prob:.1%})")
        else:
            st.success(f"Prediction: REAL NEWS ({1 - fake_prob:.1%})")

        if source == BASE_MODEL:
            st.info("Using pretrained base weights (no fine-tuned checkpoint found in models/xlm_roberta_fake).")

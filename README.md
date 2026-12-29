# Real-Time and Multilingual Fake News Detection

A real-time, multilingual fake news detection system that combines streaming data ingestion, transformer-based classification, token-level explainability, and an interactive dashboard.

## Languages Supported
- English
- Hindi
- Arabic

## Problem Statement
Most misinformation detection systems are limited to English, run offline on static batches, and act as black boxes without explaining their predictions. This project addresses those gaps by integrating Big Data streaming, multilingual NLP, and Explainable AI in a single end-to-end pipeline.

## Architecture
1. **Data Ingestion (Apache Kafka):** Streams incoming social media text payloads into the `tweets` topic in real time (with local micro-batch simulation support when no broker is running).
2. **Stream Processing (Apache Spark Structured Streaming):** Consumes micro-batches, cleans noise (URLs, HTML tags, extra symbols), and routes text for inference with checkpointing support.
3. **Classification (XLM-RoBERTa):** Fine-tuned `xlm-roberta-base` model predicting `REAL` / `FAKE` with confidence scores (alongside a lightweight TF-IDF + Logistic Regression baseline option).
4. **Explainability (SHAP):** Computes token-level attributions showing which words push predictions toward Fake or Real, exported as bar plots and heatmaps.
5. **Visualization (Streamlit):** Interactive dashboard displaying predictions, confidence scores, and SHAP explanations.

## Performance Targets
- **Offline Classification (XLM-RoBERTa):** 0.92 Accuracy, 0.91 Precision, 0.90 Recall, 0.90 F1-Score
- **Streaming Throughput:** ~2,000 messages/minute with <2s latency

## Setup & Usage
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

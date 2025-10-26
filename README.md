# AI-Driven Intrusion Detection System for Smart Networks (SDG 16)

## Overview
This repository contains a minimal but complete IDS pipeline:
- Synthetic data generator (or use your own CSV dataset)
- Preprocessing (feature engineering + scaling + encoding)
- Training: Supervised RandomForest classifier and Unsupervised IsolationForest detector
- Evaluation scripts
- FastAPI server to simulate real-time detection

## Quick start
1. Create a virtual env and install:
python -m venv .venv
source .venv/bin/activate # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

2. Generate synthetic data (optional):

3. Preprocess and train:

This saves `models/rf_model.joblib`, `models/iso_model.joblib`, and `models/scaler.joblib`.

4. Run the real-time simulation server:

Use `POST /predict` with JSON network record(s) to get detection/classification.

## Notes
- If you have a real dataset like NSL-KDD or CIC-IDS, save it as `data/traffic.csv` and adjust column mapping in `preprocess.py`.
- This is an educational/demo setup. For deployment, integrate with packet capture, Kafka/streams, proper logging, secure model storage, and monitoring.

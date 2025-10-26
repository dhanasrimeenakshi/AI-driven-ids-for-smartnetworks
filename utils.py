# utils.py
import os
import joblib
from sklearn.preprocessing import StandardScaler

def ensure_dirs():
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

def save_model(obj, name):
    ensure_dirs()
    path = f"models/{name}"
    joblib.dump(obj, path)
    print("Saved", path)
    return path

def load_model(name):
    path = f"models/{name}"
    return joblib.load(path)

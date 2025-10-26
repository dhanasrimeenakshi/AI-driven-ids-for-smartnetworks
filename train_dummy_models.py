# train_dummy_models.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
from preprocess import feature_engineer

# --- Create synthetic training data ---
data = {
    "timestamp": pd.date_range("2025-01-01", periods=300, freq="H").astype(str),
    "protocol": np.random.choice(["TCP", "UDP", "ICMP"], 300),
    "duration": np.random.rand(300),
    "bytes_sent": np.random.randint(100, 10000, 300),
    "bytes_recv": np.random.randint(100, 10000, 300),
    "src_port": np.random.randint(1000, 9000, 300),
    "dst_port": np.random.choice([80, 443, 8080, 22, 53, 25, 110], 300),
}
df = pd.DataFrame(data)

# --- Apply same preprocessing you use in realtime_server.py ---
X, _ = feature_engineer(df)

# --- Train dummy models ---
scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)

rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf.fit(Xs, np.random.randint(0, 2, len(X)))  # random labels for demo

iso = IsolationForest(random_state=42)
iso.fit(Xs)

# --- Save them ---
import os
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/rf_model.joblib")
joblib.dump(iso, "models/iso_model.joblib")
joblib.dump(scaler, "models/scaler.joblib")

print("✅ Dummy models saved to 'models/' and match current preprocessing.")

# preprocess.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# 1️⃣ Load your dataset
def load_data():
    # Replace this path with your actual CSV dataset
    df = pd.read_csv("data/synthetic_traffic.csv")
    return df

# 2️⃣ Feature engineering (must match realtime_server)
def feature_engineer(df):
    # Copy df to avoid modifying original
    df = df.copy()

    # Ensure necessary columns exist
    for col in ['bytes_sent', 'bytes_recv', 'duration', 'src_port', 'dst_port', 'protocol']:
        if col not in df.columns:
            df[col] = 0

    # Feature: ratio of bytes
    df['bytes_ratio'] = df['bytes_sent'] / (df['bytes_recv'] + 1)

    # Flow size
    df['flow_size'] = df['bytes_sent'] + df['bytes_recv']

    # Hour from timestamp (assumes timestamp is string of datetime)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['hour'] = df['timestamp'].dt.hour.fillna(0)

    # Common destination ports (example: 80, 443)
    df['is_common_dst_port'] = df['dst_port'].isin([80, 443]).astype(int)

    # Protocol encoding: simple one-hot
    df = pd.get_dummies(df, columns=['protocol'], prefix='proto')

    # ✅ Fix missing protocol columns seen during training
    protocols = ['TCP', 'UDP', 'ICMP']  # all protocols seen during training
    for proto in protocols:
        col_name = f'proto_{proto}'
        if col_name not in df.columns:
            df[col_name] = 0  # add missing protocol column

    # Target variable (assumes your dataset has 'label' column: 0 normal, 1 attack)
    if 'label' in df.columns:
        y = df['label'].astype(int)
    else:
        y = pd.Series(np.zeros(len(df)), dtype=int)  # default all normal

    # Drop original columns we don't want in X
    X = df.drop(columns=['timestamp', 'src_ip', 'dst_ip', 'label'], errors='ignore')

    return X, y

# 3️⃣ Scaler
def fit_and_save_scaler(X_train):
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler

# train_model.py
import os
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from preprocess import load_data, feature_engineer, fit_and_save_scaler
from utils import save_model, ensure_dirs

# Make sure 'models' folder exists
ensure_dirs()

def main():
    # Load data
    df = load_data()

    # Apply feature_engineer exactly like realtime_server.py
    X, y = feature_engineer(df)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Fit scaler and scale features
    scaler = fit_and_save_scaler(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Train RandomForest classifier
    print("Training RandomForest classifier...")
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
    )
    rf.fit(X_train_s, y_train)
    print("RandomForest training done.")

    # Train IsolationForest on normal-only subset
    print("Training IsolationForest on normal flows only...")
    normal_train = X_train_s[y_train == 0]
    iso = IsolationForest(
        n_estimators=200, contamination=0.05, random_state=42, n_jobs=-1
    )
    iso.fit(normal_train)
    print("IsolationForest training done.")

    # Save models and scaler
    save_model(rf, "rf_model.joblib")
    save_model(iso, "iso_model.joblib")
    joblib.dump(scaler, "models/scaler.joblib")

    # Evaluate RandomForest
    y_pred = rf.predict(X_test_s)
    print("\n=== RandomForest classification report ===")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Evaluate IsolationForest
    iso_scores = iso.decision_function(X_test_s)
    iso_pred = iso.predict(X_test_s)  # -1 anomaly, 1 normal
    iso_labels = (iso_pred == -1).astype(int)
    print("\n=== IsolationForest detection (as binary) ===")
    print(classification_report(y_test, iso_labels, digits=4))

if __name__ == "__main__":
    main()

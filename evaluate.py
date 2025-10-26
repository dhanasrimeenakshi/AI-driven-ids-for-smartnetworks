# evaluate.py
import joblib
import pandas as pd
from preprocess import load_data, feature_engineer, load_scaler
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

def evaluate_models():
    df = load_data()
    X, y = feature_engineer(df)
    scaler = load_scaler()
    X_s = scaler.transform(X)
    rf = joblib.load("models/rf_model.joblib")
    iso = joblib.load("models/iso_model.joblib")

    y_pred = rf.predict(X_s)
    print("RandomForest report:")
    print(classification_report(y, y_pred, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y, y_pred))

    iso_pred = iso.predict(X_s)
    iso_labels = (iso_pred == -1).astype(int)
    print("IsolationForest report:")
    print(classification_report(y, iso_labels, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y, iso_labels))

    # Plot confusion matrix for RF
    cm = confusion_matrix(y, y_pred)
    plt.imshow(cm, interpolation='nearest')
    plt.title("RandomForest Confusion Matrix")
    plt.colorbar()
    ticks = [0,1]
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i,j]), ha='center', va='center', color='white')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_models()

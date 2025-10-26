import joblib

rf = joblib.load("models/rf_model.joblib")
try:
    print("RandomForest features:", rf.feature_names_in_)
except AttributeError:
    print("This model doesn't have feature_names_in_.")

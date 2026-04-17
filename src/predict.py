import joblib
import pandas as pd
from src.preprocessing import preprocess_data

def load_model(path='models/model.pkl'):
    return joblib.load(path)

def predict(data,preprocessor, model):
    df = pd.DataFrame([data])
    X = preprocess_data(df)
    X_tr = preprocessor.transform(X)
    probs = model.predict_proba(X_tr)[0][1]
    return probs
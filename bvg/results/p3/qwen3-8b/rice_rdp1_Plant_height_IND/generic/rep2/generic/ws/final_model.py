
import numpy as np
import joblib

def fit_predict(X_train, y_train, X_new):
    model = joblib.load('final_model.pkl')
    return model.predict(X_new)

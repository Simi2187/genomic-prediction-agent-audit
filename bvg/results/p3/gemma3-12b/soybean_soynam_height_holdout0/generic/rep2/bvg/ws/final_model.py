
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from sklearn.linear_model import Ridge

# Load the scaler and the model
scaler = joblib.load("scaler.joblib")
model = joblib.load("ridge_model.joblib")

def fit_predict(X_train, y_train, X_new):
    # Scale the new data using the pre-trained scaler
    X_new = scaler.transform(X_new)
    
    # Make predictions using the pre-trained model
    return model.predict(X_new)


import numpy as np
from sklearn.linear_model import ElasticNet
import joblib  # Import joblib for saving the model

# Load the trained model
alpha = 1.0
l1_ratio = 0.5
model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)

def fit_predict(X_train, y_train, X_new):
    model.fit(X_train, y_train)
    return model.predict(X_new)

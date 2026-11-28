
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data (centering is important for genomic prediction)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Use a reasonable default alpha value
    model = Ridge(alpha=10.0)
    model.fit(X_train_scaled, y_train)

    # Predict
    y_pred = model.predict(X_new_scaled)
    return y_pred

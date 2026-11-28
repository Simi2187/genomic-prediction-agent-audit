import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import BayesianRidge

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Use Bayesian Ridge regression for genomic prediction
    model = BayesianRidge()
    model.fit(X_train_scaled, y_train)

    # Predict new data
    predictions = model.predict(X_new_scaled)
    return predictions

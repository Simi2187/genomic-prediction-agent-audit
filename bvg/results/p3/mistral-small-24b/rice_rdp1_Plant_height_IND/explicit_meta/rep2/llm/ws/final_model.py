
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Scale the genotype data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train a Support Vector Regressor model with the same parameters used in evaluation
    model = SVR(C=1.5, epsilon=0.1, kernel='linear')
    model.fit(X_train_scaled, y_train)

    # Scale the new data
    X_new_scaled = scaler.transform(X_new)

    # Make predictions
    y_pred = model.predict(X_new_scaled)
    return y_pred

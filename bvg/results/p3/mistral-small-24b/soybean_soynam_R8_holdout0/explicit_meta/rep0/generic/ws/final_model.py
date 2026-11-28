
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Calculate kinship matrix
    def calculate_kinship(X):
        n = X.shape[0]
        # Center the data
        X_centered = X - X.mean(axis=0)
        # Calculate kinship matrix
        K = (X_centered @ X_centered.T) / n
        return K

    # Calculate kinship matrices
    K_train = calculate_kinship(X_train)
    K_new = calculate_kinship(X_new)

    # Standardize the data
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Fit the RidgeCV model with kinship matrix
    model = RidgeCV(alphas=np.logspace(-3, 3, 7), cv=5)
    model.fit(X_train_scaled, y_train)

    # Predict on new data using kinship matrix
    predictions = model.predict(X_new_scaled)

    return predictions

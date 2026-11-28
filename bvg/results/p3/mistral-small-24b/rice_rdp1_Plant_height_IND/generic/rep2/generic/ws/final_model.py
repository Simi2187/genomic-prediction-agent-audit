
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Ridge Regression model with optimized alpha
    model = RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5)
    model.fit(X_train_scaled, y_train)

    # Predict on the new data
    return model.predict(X_new_scaled)
